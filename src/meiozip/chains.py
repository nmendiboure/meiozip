"""The beads of the chromosomes, their bonds and their homologs.

Bead order: pair 0 homolog A, pair 0 homolog B, pair 1 homolog A, ...
An SC pair is bead i of A facing bead i of B. They are in the order of
the beads: two neighbours on a chromosome are k and k + 1.
"""

from typing import NamedTuple

import numpy as np

AXIS, TELOMERE, DSB = 0, 1, 2   # bead types
TYPE_NAMES = ["axis", "telomere", "dsb"]


class Chains(NamedTuple):
    chain: np.ndarray       # chromosome of each bead: 0, 1, 2...
    pair: np.ndarray        # homolog pair of each bead
    position: np.ndarray    # place of each bead along its chromosome, from 0
    bead_type: np.ndarray   # AXIS, TELOMERE or DSB
    partner: np.ndarray     # the homologous bead, facing it
    bonds: np.ndarray       # (n, 2) beads tied by an axis spring
    angles: np.ndarray      # (n, 3) bead triplets that resist bending
    sc_pairs: np.ndarray    # (n, 2) bead of A, bead of B
    sc_dsb: np.ndarray      # True if an SC pair holds a DSB
    circular: bool


def pick_dsb(config, rng):
    """The DSB positions of each pair: the chosen ones, then random ones."""
    beads = config["chromosomes"]["n_beads"]
    circular = config["chromosomes"]["circular"]
    dsb = [set() for _ in beads]
    # The ones chosen in the config
    for pair, bead in config["dsb"]["beads"]:
        dsb[pair].add(bead)

    # Then random ones, up to n per pair, never on a telomere
    for pair, n in enumerate(beads):
        free = [b for b in range(n) if circular or 0 < b < n - 1]
        free = [b for b in free if b not in dsb[pair]]
        missing = config["dsb"]["n"] - len(dsb[pair])
        if missing > len(free):
            raise ValueError(f"pair {pair}: not enough beads for the DSBs")
        if missing > 0:
            dsb[pair].update(rng.choice(free, missing, replace=False).tolist())
    return [sorted(d) for d in dsb]


def make_chains(config, rng):
    """All the beads of the cell. rng picks the DSBs."""
    beads = config["chromosomes"]["n_beads"]
    circular = config["chromosomes"]["circular"]
    dsb = pick_dsb(config, rng)

    chain, pair, position, bead_type = [], [], [], []
    bonds, angles, sc_pairs, sc_dsb = [], [], [], []
    first = 0  # index of the first bead of the current chromosome
    for p, n in enumerate(beads):
        first_a, first_b = first, first + n
        for c, start in enumerate((first_a, first_b)):
            # The beads
            for b in range(n):
                chain.append(2 * p + c)
                pair.append(p)
                position.append(b)
                ends = b in (0, n - 1)
                bead_type.append(TELOMERE if ends and not circular else AXIS)

            # Bonds b -- b+1, and the last to the first for a ring
            for b in range(n - 1):
                bonds.append([start + b, start + b + 1])
            if circular:
                bonds.append([start + n - 1, start])

            # Angles b-1, b, b+1, around the ring if circular
            middle = range(n) if circular else range(1, n - 1)
            for b in middle:
                angles.append([start + (b - 1) % n, start + b,
                               start + (b + 1) % n])

        # SC pairs: each bead of A with the same one of B
        for b in range(n):
            sc_pairs.append([first_a + b, first_b + b])
            sc_dsb.append(b in dsb[p])
        first += 2 * n

    # The break is on one homolog only, A or B at random
    bead_type = np.array(bead_type, np.int8)
    sc_pairs = np.array(sc_pairs, np.int32)
    sc_dsb = np.array(sc_dsb, bool)
    for a, b in sc_pairs[sc_dsb]:
        bead_type[rng.choice([a, b])] = DSB

    # The bead facing each bead
    partner = np.empty(len(bead_type), np.int32)
    partner[sc_pairs[:, 0]] = sc_pairs[:, 1]
    partner[sc_pairs[:, 1]] = sc_pairs[:, 0]

    return Chains(
        chain=np.array(chain, np.int32),
        pair=np.array(pair, np.int32),
        position=np.array(position, np.int32),
        bead_type=bead_type,
        partner=partner,
        bonds=np.array(bonds, np.int32).reshape(-1, 2),
        angles=np.array(angles, np.int32).reshape(-1, 3),
        sc_pairs=sc_pairs,
        sc_dsb=sc_dsb,
        circular=circular,
    )
