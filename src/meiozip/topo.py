"""Topo II: two beads that touch may pass through each other.

An open gate switches off the WCA between two beads (see forces.py).
neighbours.gate[i] = the bead that bead i may pass through, -1 if none.
"""

import numpy as np
from numba import njit

from meiozip.forces import CUTOFF, distance


@njit(cache=True)
def update_gates(x, neighbours, partner, p_open):
    """Close the gates of beads now apart, then open new ones.

    p_open: chance that two touching beads open a gate during this step.
    Returns the number of gates opened.
    """
    gate = neighbours.gate

    # Close only once the beads are apart: the WCA never comes back on
    # between beads that overlap
    for i in range(len(x)):
        j = gate[i]
        if j > i and distance(x, i, j) >= CUTOFF:
            gate[i] = -1
            gate[j] = -1

    opened = 0
    for n in range(neighbours.count[0]):
        i, j = neighbours.pairs[n, 0], neighbours.pairs[n, 1]
        # One gate per bead, and never inside an SC pair: Topo II cuts the
        # axes, not the SC
        if gate[i] >= 0 or gate[j] >= 0 or partner[i] == j:
            continue
        if distance(x, i, j) < CUTOFF and np.random.random() < p_open:
            gate[i] = j
            gate[j] = i
            opened += 1
    return opened


@njit(cache=True)
def through_gate(bonds, gate, b1, b2):
    """True if a gate is open between a bead of bond b1 and one of b2."""
    for a in (bonds[b1, 0], bonds[b1, 1]):
        g = gate[a]
        if g >= 0 and (g == bonds[b2, 0] or g == bonds[b2, 1]):
            return True
    return False
