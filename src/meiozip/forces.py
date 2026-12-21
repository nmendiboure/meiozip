"""The forces on the beads: a Kremer-Grest bead chain.

Reduced units (see units.py): lengths in sigma (one bead), energies in
kT, forces in kT / sigma. The model is the standard bead-spring polymer
of Kremer et al., 1990, J Chem Phys:
- WCA: hard beads, no two beads overlap (bonded or not)
- FENE: axis bonds that can never stretch past lmax
- bending: stiffness of the axis
plus the nuclear envelope (a WCA wall) and the springs of the SC links.

Chains cannot pass through each other: two bonds can only cross if
their 4 end beads come closer than about lmax / sqrt(2); with lmax = 1.3,
that is 0.92, which costs > 70 kT of WCA energy (see docs/physics.md).

Each add_* function adds its forces to f and returns its energy (the
energy is only used by the tests, to check the forces).
"""

from math import inf, log, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

CUTOFF = 2.0 ** (1.0 / 6.0)   # WCA range, sigma: at this distance U = 0
SKIN = 0.4                    # extra reach of the neighbour list, sigma


class ForceParams(NamedTuple):
    """All in reduced units: sigma, kT, kT / sigma^2."""
    fene_k: float        # FENE stiffness, kT / sigma^2
    fene_lmax: float     # FENE maximum bond length, sigma
    bending: float       # bending stiffness, kT
    wall_radius: float   # nucleus radius, sigma
    sc_k: float          # SC link spring, kT / sigma^2
    sc_l0: float         # rest length of a closed SC pair, sigma


# Loops work on x, y, z one by one: no small arrays made inside a loop,
# which would be slow.

@njit(cache=True)
def distance(x, a, b):
    return sqrt((x[b, 0] - x[a, 0]) ** 2 + (x[b, 1] - x[a, 1]) ** 2
                + (x[b, 2] - x[a, 2]) ** 2)


@njit(cache=True)
def pull_together(x, a, b, d, tension, f):
    """Force of size tension along the line a-b: > 0 pulls a and b together."""
    for axis in range(3):
        pull = tension * (x[b, axis] - x[a, axis]) / d
        f[a, axis] += pull
        f[b, axis] -= pull


@njit(cache=True)
def wca(d):
    """Hard-bead repulsion at distance d. Returns (energy, push).

    U = 4 [(1/d)^12 - (1/d)^6] + 1   if d < 2^(1/6), else 0
    (d: distance between the 2 bead centers, sigma; energy in kT)
    It is the Lennard-Jones potential cut at its minimum and lifted by
    1 kT, so that only its repulsive part is left (Weeks et al., 1971,
    J Chem Phys). push = -dU/dd > 0 pushes the beads apart.
    """
    if d >= CUTOFF:
        return 0.0, 0.0
    s6 = (1.0 / d) ** 6
    return 4.0 * (s6 * s6 - s6) + 1.0, 24.0 * (2.0 * s6 * s6 - s6) / d


@njit(cache=True)
def fene(d, k, lmax):
    """FENE bond at length d. Returns (energy, tension).

    U = -k lmax^2 / 2 ln(1 - (d / lmax)^2)
    (k: stiffness, kT / sigma^2; lmax: maximum length, sigma; d < lmax)
    Like a spring k when short, infinitely stiff near lmax: the bond
    never gets longer than lmax. tension = dU/dd > 0 pulls the beads together.
    """
    if d >= lmax:
        raise ValueError("an axis bond reached the FENE maximum length: "
                         "the time step is too large")
    stretch = 1.0 - (d / lmax) ** 2
    return -0.5 * k * lmax * lmax * log(stretch), k * d / stretch


@njit(cache=True)
def add_bonds(x, bonds, k, lmax, f, tension):
    """The axis bonds: FENE + WCA, as in Kremer-Grest.

    tension[n] = net tension of bond n, kT / sigma: > 0 when stretched.
    At rest the FENE pull and the WCA push cancel, near d = 0.95.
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
    """Resistance to bending at the middle bead of each triplet a-b-c.

    E = bending (1 - cos theta)
    (bending: stiffness, kT; theta: angle between the bonds a->b and
    b->c, 0 when straight. Persistence length = bending x bond length.)
    """
    energy = 0.0
    for n in range(len(angles)):
        a, b, c = angles[n, 0], angles[n, 1], angles[n, 2]
        l1 = distance(x, a, b)
        l2 = distance(x, b, c)
        cos = 0.0
        for axis in range(3):
            cos += ((x[b, axis] - x[a, axis]) * (x[c, axis] - x[b, axis])
                    / (l1 * l2))
        energy += bending * (1.0 - cos)
        # Minus the slope of E for a and for c; b gets the opposite of both
        for axis in range(3):
            u1 = (x[b, axis] - x[a, axis]) / l1  # unit vector a->b
            u2 = (x[c, axis] - x[b, axis]) / l2  # unit vector b->c
            fa = -bending * (u2 - cos * u1) / l1
            fc = bending * (u1 - cos * u2) / l2
            f[a, axis] += fa
            f[c, axis] += fc
            f[b, axis] -= fa + fc
    return energy


def bond_partners(bonds, n_beads):
    """(n_beads, 2) the beads bonded to each bead, -1 if none (chain end)."""
    partners = np.full((n_beads, 2), -1, np.int64)
    for a, b in bonds:
        partners[a, 0 if partners[a, 0] < 0 else 1] = b
        partners[b, 0 if partners[b, 0] < 0 else 1] = a
    return partners


class Neighbours(NamedTuple):
    """Non-bonded pairs close enough to touch soon: only they are checked."""
    pairs: np.ndarray     # (room, 2) the pairs, the first `count` are used
    count: np.ndarray     # (1,) number of pairs in the list
    x_ref: np.ndarray     # (n_beads, 3) positions when the list was made
    partners: np.ndarray  # (n_beads, 2) bonded beads, left out of the list
    gate: np.ndarray      # (n_beads,) Topo II: the bead each bead may pass
                          # through, -1 if none (topo.py)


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

    Two beads can only come within CUTOFF if one of them moved by SKIN / 2:
    until then, the pairs closer than CUTOFF + SKIN are all the pairs
    that can touch. The result is the same as checking every pair.
    Bonded pairs are left out: their WCA is in add_bonds.
    """
    moved = 0.0
    for i in range(len(x)):
        d2 = 0.0
        for axis in range(3):
            d2 += (x[i, axis] - neighbours.x_ref[i, axis]) ** 2
        moved = max(moved, d2)
    if moved <= (SKIN / 2) ** 2:
        return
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
def add_excluded_volume(x, neighbours, f):
    """WCA between all non-bonded pairs of the neighbour list, except the
    pairs with an open Topo II gate."""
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


@njit(cache=True)
def add_wall(x, radius, f):
    """The envelope: WCA between each bead and a bead just outside it.

    U = WCA(radius + 1/2 - r)
    (r: distance of the bead center to the nucleus center, sigma;
    radius + 1/2 - r: distance to a bead touching the envelope from
    outside, at radius + 1/2. A bead center stays near radius - 1/2 or
    further in, where its surface touches the envelope.)
    """
    energy = 0.0
    for i in range(len(x)):
        r = sqrt(x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2)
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
    """The springs of the closed SC pairs.

    E = k / 2 (d - rest)^2
    (k: stiffness, kT / sigma^2; d: distance of the 2 beads, sigma;
    rest: rest length, sigma)
    """
    energy = 0.0
    for n in range(len(sc_pairs)):
        if closed[n]:
            a, b = sc_pairs[n, 0], sc_pairs[n, 1]
            d = distance(x, a, b)
            pull_together(x, a, b, d, k * (d - rest), f)
            energy += 0.5 * k * (d - rest) ** 2
    return energy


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
    energy += add_excluded_volume(x, neighbours, f)
    energy += add_wall(x, p.wall_radius, f)
    energy += add_sc_links(x, sc_pairs, sc_closed, p.sc_k, p.sc_l0, f)
    return energy
