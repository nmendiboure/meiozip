"""Topoisomerase II: lets two touching beads pass through each other.

Chains never cross on their own (forces.py). Topo II cuts one DNA
segment, lets another one through and seals the cut again. Here, two
beads of the axes that touch (closer than the WCA range) open a gate
at a rate topo.rate: while the gate is open, their WCA is off and
they can pass through each other, so can their bonds. The gate closes
by itself as soon as the two beads are out of reach again: the WCA is
never switched back on between beads that overlap.

One parameter only: the passage rate per contact. How long a gate stays
open is not chosen: it is the time the two beads take to drift apart,
about tau (b^2 / D).

Never between the two beads of an SC pair: Topo II cuts the axes, not
the SC. An arm caught between two SC links can only get out through
one of the axes.

neighbours.gate[i] = the bead that bead i may pass through, -1 if
none. A bead has at most one gate at a time (one enzyme on one segment).
"""

import numpy as np
from numba import njit

from meiozip.forces import CUTOFF, distance


@njit(cache=True)
def update_gates(x, neighbours, partner, p_open):
    """Close the gates of beads out of reach, open new ones.

    partner[i]: the bead facing bead i in its SC pair, never gated with it.
    p_open = 1 - exp(-rate dt): chance that a touching pair opens a gate
    during one step (rate: gate openings per contact, 1 / tau; dt, tau).
    Returns the number of gates opened.
    """
    gate = neighbours.gate
    for i in range(len(x)):
        j = gate[i]
        if j > i and distance(x, i, j) >= CUTOFF:
            gate[i] = -1
            gate[j] = -1
    opened = 0
    for n in range(neighbours.count[0]):
        i, j = neighbours.pairs[n, 0], neighbours.pairs[n, 1]
        if gate[i] >= 0 or gate[j] >= 0 or partner[i] == j:
            continue
        if distance(x, i, j) < CUTOFF and np.random.random() < p_open:
            gate[i] = j
            gate[j] = i
            opened += 1
    return opened


@njit(cache=True)
def through_gate(bonds, gate, b1, b2):
    """True if bonds b1 and b2 have a bead each on the two sides of a gate."""
    for a in (bonds[b1, 0], bonds[b1, 1]):
        g = gate[a]
        if g >= 0 and (g == bonds[b2, 0] or g == bonds[b2, 1]):
            return True
    return False
