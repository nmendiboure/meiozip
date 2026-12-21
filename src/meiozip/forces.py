"""The forces on the beads: a Kremer-Grest bead chain.

Reduced units: lengths in sigma, energies in kT, forces in kT / sigma.
The equations and why chains never cross are in docs/physics.md.

Each add_* function adds its forces to f and returns its energy (only
used by the tests, to check the forces).
"""

from math import inf, log, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

CUTOFF = 2.0 ** (1.0 / 6.0)   # WCA range, sigma: no force beyond
SKIN = 0.4                    # extra reach of the neighbour list, sigma


class ForceParams(NamedTuple):
    fene_k: float        # FENE stiffness, kT / sigma^2
    fene_lmax: float     # FENE maximum bond length, sigma
    bending: float       # bending stiffness, kT
    wall_radius: float   # nucleus radius, sigma
    sc_k: float          # SC link spring, kT / sigma^2
    sc_l0: float         # rest length of a closed SC pair, sigma


###############################################################################
# Tools
#
# Loops go over x, y, z one by one: small arrays made inside a loop would
# be slow.
###############################################################################

@njit(cache=True)
def distance(x, a, b):
    return sqrt((x[b, 0] - x[a, 0]) ** 2 + (x[b, 1] - x[a, 1]) ** 2
                + (x[b, 2] - x[a, 2]) ** 2)


@njit(cache=True)
def pull_together(x, a, b, d, tension, f):
    """Pull a and b toward each other (tension > 0) or push them apart."""
    for axis in range(3):
        pull = tension * (x[b, axis] - x[a, axis]) / d
        f[a, axis] += pull
        f[b, axis] -= pull


###############################################################################
# Energy and force between two beads
###############################################################################

@njit(cache=True)
def wca(d):
    """Hard-bead repulsion at distance d. Returns (energy, push)."""
    # U = 4 [(1/d)^12 - (1/d)^6] + 1, only when closer than CUTOFF
    if d >= CUTOFF:
        return 0.0, 0.0
    s6 = (1.0 / d) ** 6
    return 4.0 * (s6 * s6 - s6) + 1.0, 24.0 * (2.0 * s6 * s6 - s6) / d


@njit(cache=True)
def fene(d, k, lmax):
    """Axis bond of length d. Returns (energy, tension)."""
    if d >= lmax:
        raise ValueError("an axis bond reached the FENE maximum length: "
                         "the time step is too large")
    # U = -k lmax^2 / 2 ln(1 - (d / lmax)^2)
    # Like a spring k when short, infinitely stiff near lmax
    stretch = 1.0 - (d / lmax) ** 2
    return -0.5 * k * lmax * lmax * log(stretch), k * d / stretch


###############################################################################
# Axis: bonds and bending
###############################################################################

@njit(cache=True)
def add_bonds(x, bonds, k, lmax, f, tension):
    """Axis bonds: FENE pull + WCA push.

    tension[n]: net tension of bond n, > 0 when stretched.
    """
    energy = 0.0
    for n in range(len(bonds)):
        a, b = bonds[n, 0], bonds[n, 1]
        d = distance(x, a, b)
        e_fene, pull = fene(d, k, lmax)
        e_wca, push = wca(d)
        tension[n] = pull - push
        pull_together(x, a, b, d, tension[n], f)
        energy += e_fene + e_wca
    return energy


@njit(cache=True)
def add_bending(x, angles, bending, f):
    """Resistance to bending at the middle bead of each triplet a-b-c."""
    energy = 0.0
    for n in range(len(angles)):
        a, b, c = angles[n, 0], angles[n, 1], angles[n, 2]
        # Cosine of the angle theta between a->b and b->c, 0 if straight
        l1 = distance(x, a, b)
        l2 = distance(x, b, c)
        cos = 0.0
        for axis in range(3):
            cos += ((x[b, axis] - x[a, axis]) * (x[c, axis] - x[b, axis])
                    / (l1 * l2))
        # E = bending (1 - cos theta)
        energy += bending * (1.0 - cos)
        # Its forces on a and c; b gets the opposite of both
        for axis in range(3):
            u1 = (x[b, axis] - x[a, axis]) / l1  # unit vector a->b
            u2 = (x[c, axis] - x[b, axis]) / l2  # unit vector b->c
            fa = -bending * (u2 - cos * u1) / l1
            fc = bending * (u1 - cos * u2) / l2
            f[a, axis] += fa
            f[c, axis] += fc
            f[b, axis] -= fa + fc
    return energy


###############################################################################
# Hard beads: WCA between beads that are not bonded
#
# Checking every pair at each step would be slow: we keep a list of the
# pairs close enough to touch soon.
###############################################################################

class Neighbours(NamedTuple):
    pairs: np.ndarray     # (room, 2) the pairs, the first `count` are used
    count: np.ndarray     # (1,) number of pairs in the list
    x_ref: np.ndarray     # (n_beads, 3) positions when the list was made
    partners: np.ndarray  # (n_beads, 2) bonded beads, left out of the list
    gate: np.ndarray      # (n_beads,) bead it may pass through (topo.py)


def bond_partners(bonds, n_beads):
    """(n_beads, 2) the beads bonded to each bead, -1 if none."""
    partners = np.full((n_beads, 2), -1, np.int64)
    for a, b in bonds:
        partners[a, 0 if partners[a, 0] < 0 else 1] = b
        partners[b, 0 if partners[b, 0] < 0 else 1] = a
    return partners


def make_neighbours(bonds, n_beads):
    return Neighbours(
        pairs=np.zeros((n_beads * (n_beads - 1) // 2, 2), np.int64),
        count=np.zeros(1, np.int64),
        x_ref=np.full((n_beads, 3), inf),   # inf: made at the first call
        partners=bond_partners(bonds, n_beads),
        gate=np.full(n_beads, -1, np.int64),
    )


@njit(cache=True)
def update_neighbours(x, neighbours):
    """Remake the list if a bead moved more than SKIN / 2 since the last one.

    Until then, no pair outside the list can touch.
    """
    # Largest move (squared) since the list was made
    moved = 0.0
    for i in range(len(x)):
        d2 = 0.0
        for axis in range(3):
            d2 += (x[i, axis] - neighbours.x_ref[i, axis]) ** 2
        moved = max(moved, d2)
    if moved <= (SKIN / 2) ** 2:
        return

    # Keep all the pairs closer than reach, but not the bonded ones
    reach = CUTOFF + SKIN
    partners = neighbours.partners
    count = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if j == partners[i, 0] or j == partners[i, 1]:
                continue
            if distance(x, i, j) < reach:
                neighbours.pairs[count, 0] = i
                neighbours.pairs[count, 1] = j
                count += 1
    neighbours.count[0] = count
    neighbours.x_ref[:] = x


@njit(cache=True)
def add_wca(x, neighbours, f):
    """WCA between the pairs of the list, except through a Topo II gate."""
    energy = 0.0
    for n in range(neighbours.count[0]):
        i, j = neighbours.pairs[n, 0], neighbours.pairs[n, 1]
        if neighbours.gate[i] == j:
            continue
        d = distance(x, i, j)
        e, push = wca(d)
        if push != 0.0:
            pull_together(x, i, j, d, -push, f)
            energy += e
    return energy


###############################################################################
# Envelope and SC links
###############################################################################

@njit(cache=True)
def add_wall(x, radius, f):
    """The envelope pushes the beads back inside."""
    energy = 0.0
    for i in range(len(x)):
        r = sqrt(x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2)
        # WCA with a bead that would touch the envelope from outside
        d = radius + 0.5 - r
        if d >= CUTOFF:
            continue
        if d <= 0.0:
            raise ValueError("a bead went through the envelope: "
                             "the time step is too large")
        e, push = wca(d)
        energy += e
        for axis in range(3):
            f[i, axis] -= push * x[i, axis] / r   # inward
    return energy


@njit(cache=True)
def add_sc_links(x, sc_pairs, closed, k, rest, f):
    """Springs of the closed SC pairs."""
    energy = 0.0
    for n in range(len(sc_pairs)):
        if closed[n]:
            a, b = sc_pairs[n, 0], sc_pairs[n, 1]
            # E = k / 2 (d - rest)^2
            d = distance(x, a, b)
            pull_together(x, a, b, d, k * (d - rest), f)
            energy += 0.5 * k * (d - rest) ** 2
    return energy


###############################################################################
# All the forces
###############################################################################

@njit(cache=True)
def compute_forces(x, bonds, angles, sc_pairs, sc_closed, params,
                   neighbours, f, tension):
    """All the forces: f (n_beads, 3) and tension (n_bonds), kT / sigma.

    Returns the total energy, kT.
    """
    f[:] = 0.0
    p = params
    energy = add_bonds(x, bonds, p.fene_k, p.fene_lmax, f, tension)
    energy += add_bending(x, angles, p.bending, f)
    update_neighbours(x, neighbours)
    energy += add_wca(x, neighbours, f)
    energy += add_wall(x, p.wall_radius, f)
    energy += add_sc_links(x, sc_pairs, sc_closed, p.sc_k, p.sc_l0, f)
    return energy
