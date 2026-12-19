"""The forces on the beads, in pN. Positions in nm, energies in pN nm.

Each add_* function adds its forces to f and returns its energy (the
energy is only used by the tests, to check the forces).
"""

from math import inf, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

SKIN = 1.0   # the neighbour list reaches this x bead_nm past contact


class ForceParams(NamedTuple):
    bond_k: float        # axis spring, pN/nm
    bond_rest: float     # rest length of an axis bond, nm
    bending: float       # bending stiffness, pN nm
    repulsion_k: float   # pN/nm
    diameter: float      # two beads closer than this push apart, nm
    skin: float          # extra reach of the neighbour list, nm
    wall_k: float        # pN/nm
    wall_radius: float   # bead centers stay inside this sphere, nm
    tether_k: float      # pN/nm
    tether_radius: float # attached telomeres are pulled to this sphere, nm
    sc_k: float          # pN/nm
    sc_rest: float       # rest length of a closed SC pair, nm


def make_params(config):
    kT = config["physics"]["kT_pN_nm"]
    bead_nm = config["chromosomes"]["bead_nm"]
    # Bead centers stay half a bead inside the envelope
    inside = config["nucleus"]["radius_nm"] - bead_nm / 2
    return ForceParams(
        bond_k=float(config["axis"]["spring_pN_nm"]),
        bond_rest=float(bead_nm),
        bending=float(config["axis"]["bending_kT"] * kT),
        repulsion_k=float(config["axis"]["repulsion_pN_nm"]),
        diameter=float(bead_nm),
        skin=float(SKIN * bead_nm),
        wall_k=float(config["nucleus"]["wall_spring_pN_nm"]),
        wall_radius=float(inside),
        tether_k=float(config["telomeres"]["spring_pN_nm"]),
        tether_radius=float(inside),
        sc_k=float(config["sc"]["spring_pN_nm"]),
        sc_rest=float(config["sc"]["link_nm"]),
    )


# Loops work on x, y, z one by one: no small arrays made inside a loop,
# which would be slow.

@njit(cache=True)
def distance(x, a, b):
    return sqrt((x[b, 0] - x[a, 0]) ** 2 + (x[b, 1] - x[a, 1]) ** 2
                + (x[b, 2] - x[a, 2]) ** 2)


@njit(cache=True)
def spring(x, a, b, k, rest, f):
    """Harmonic spring between beads a and b. Returns (energy, tension).

    E = k / 2 (d - rest)^2
    (k: stiffness, d: distance between the 2 beads, rest: rest length)
    The tension T = k (d - rest) is > 0 when stretched, < 0 when squeezed.
    """
    d = distance(x, a, b)
    tension = k * (d - rest)
    # A stretched spring pulls a toward b and b toward a
    for axis in range(3):
        pull = tension * (x[b, axis] - x[a, axis]) / d
        f[a, axis] += pull
        f[b, axis] -= pull
    return 0.5 * k * (d - rest) ** 2, tension


@njit(cache=True)
def add_bonds(x, bonds, k, rest, f, tension):
    """The axis springs. tension[n] = tension of bond n, in pN."""
    energy = 0.0
    for n in range(len(bonds)):
        e, tension[n] = spring(x, bonds[n, 0], bonds[n, 1], k, rest, f)
        energy += e
    return energy


@njit(cache=True)
def add_sc_links(x, sc_pairs, closed, k, rest, f):
    """The springs of the closed SC pairs."""
    energy = 0.0
    for n in range(len(sc_pairs)):
        if closed[n]:
            energy += spring(x, sc_pairs[n, 0], sc_pairs[n, 1], k, rest, f)[0]
    return energy


@njit(cache=True)
def add_bending(x, angles, bending, f):
    """Resistance to bending at the middle bead of each triplet a-b-c.

    E = bending (1 - cos theta)
    (theta: angle between the bonds a->b and b->c, 0 when straight)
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


class Neighbours(NamedTuple):
    """Bead pairs close enough to touch soon: only they are checked."""
    pairs: np.ndarray   # (room, 2) the pairs, the first `count` are used
    count: np.ndarray   # (1,) number of pairs in the list
    x_ref: np.ndarray   # (n_beads, 3) positions when the list was made


def make_neighbours(n_beads):
    return Neighbours(
        pairs=np.zeros((n_beads * (n_beads - 1) // 2, 2), np.int64),
        count=np.zeros(1, np.int64),
        x_ref=np.full((n_beads, 3), inf),   # inf: made at the first call
    )


@njit(cache=True)
def update_neighbours(x, neighbours, diameter, skin):
    """Remake the list if a bead moved more than skin / 2 since the last one.

    Two beads can only come into contact (d < diameter) if one of them
    moved by skin / 2: until then, the pairs closer than diameter + skin
    are all the pairs that can touch. The result is the same as checking
    every pair, only faster.
    """
    moved = 0.0
    for i in range(len(x)):
        d2 = 0.0
        for axis in range(3):
            d2 += (x[i, axis] - neighbours.x_ref[i, axis]) ** 2
        moved = max(moved, d2)
    if moved <= (skin / 2) ** 2:
        return
    reach = diameter + skin
    count = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if distance(x, i, j) < reach:
                neighbours.pairs[count, 0] = i
                neighbours.pairs[count, 1] = j
                count += 1
    neighbours.count[0] = count
    neighbours.x_ref[:] = x


@njit(cache=True)
def add_repulsion(x, neighbours, k, diameter, f):
    """Excluded volume: two beads closer than diameter push apart.

    E = k / 2 (diameter - d)^2 if d < diameter, else 0
    (d: distance between the 2 beads)
    Bonded pairs too: at rest length they just touch.
    """
    energy = 0.0
    for n in range(neighbours.count[0]):
        i, j = neighbours.pairs[n, 0], neighbours.pairs[n, 1]
        d = distance(x, i, j)
        if d >= diameter:
            continue
        overlap = diameter - d
        energy += 0.5 * k * overlap ** 2
        for axis in range(3):
            push = k * overlap * (x[j, axis] - x[i, axis]) / d
            f[i, axis] -= push
            f[j, axis] += push
    return energy


@njit(cache=True)
def radial_pull(x, i, k, radius, f):
    """Spring pulling bead i to the sphere of this radius, along the radius.

    E = k / 2 (r - radius)^2
    (r: distance of the bead to the nucleus center)
    """
    r = sqrt(x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2)
    for axis in range(3):
        f[i, axis] -= k * (r - radius) * x[i, axis] / r
    return 0.5 * k * (r - radius) ** 2


@njit(cache=True)
def add_wall(x, k, radius, f):
    """The envelope pushes back a bead that goes out of the sphere."""
    energy = 0.0
    for i in range(len(x)):
        if x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2 > radius ** 2:
            energy += radial_pull(x, i, k, radius, f)
    return energy


@njit(cache=True)
def add_tethers(x, beads, k, radius, f):
    """Attached telomeres are held on the envelope, free to slide along it."""
    energy = 0.0
    for i in beads:
        energy += radial_pull(x, i, k, radius, f)
    return energy


@njit(cache=True)
def compute_forces(x, bonds, angles, tethered, sc_pairs, sc_closed, params,
                   neighbours, f, tension):
    """All the forces: f (n_beads, 3) in pN, and tension (n_bonds) in pN.

    Returns the total energy in pN nm.
    """
    f[:] = 0.0
    p = params
    energy = add_bonds(x, bonds, p.bond_k, p.bond_rest, f, tension)
    energy += add_bending(x, angles, p.bending, f)
    update_neighbours(x, neighbours, p.diameter, p.skin)
    energy += add_repulsion(x, neighbours, p.repulsion_k, p.diameter, f)
    energy += add_wall(x, p.wall_k, p.wall_radius, f)
    energy += add_tethers(x, tethered, p.tether_k, p.tether_radius, f)
    energy += add_sc_links(x, sc_pairs, sc_closed, p.sc_k, p.sc_rest, f)
    return energy
