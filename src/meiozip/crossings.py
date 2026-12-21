"""Find the axis bonds that pass through each other during one step.

Used by the tests: chains must only cross through a Topo II gate.
Bond AB and bond CD cross when their segments touch. For that the 4
beads must be in one plane, so we look for the times when the volume of
the tetrahedron ABCD is 0, then check that the segments really touch.
"""

from math import sqrt

import numpy as np
from numba import njit

BISECTIONS = 40
CLOSE = 1.0e-3   # sigma: segments closer than this touch
MARGIN = 0.5     # sigma: more than a step can move a midpoint (0.2)


###############################################################################
# When are the 4 beads in one plane?
###############################################################################

@njit(cache=True)
def triple(r, i, j, k):
    """r[i] . (r[j] x r[k]) for rows i, j, k of r."""
    return (r[i, 0] * (r[j, 1] * r[k, 2] - r[j, 2] * r[k, 1])
            + r[i, 1] * (r[j, 2] * r[k, 0] - r[j, 0] * r[k, 2])
            + r[i, 2] * (r[j, 0] * r[k, 1] - r[j, 1] * r[k, 0]))


@njit(cache=True)
def volume_cubic(x0, x1, a, b, c, d, r):
    """Volume of ABCD during the step: c0 + c1 t + c2 t^2 + c3 t^3.

    t goes from 0 (beads at x0) to 1 (beads at x1), in a straight line.
    r: scratch room, (6, 3).
    """
    # B - A, C - A and D - A: at the start, and their change in the step
    for axis in range(3):
        r[0, axis] = x0[b, axis] - x0[a, axis]
        r[1, axis] = (x1[b, axis] - x1[a, axis]) - r[0, axis]
        r[2, axis] = x0[c, axis] - x0[a, axis]
        r[3, axis] = (x1[c, axis] - x1[a, axis]) - r[2, axis]
        r[4, axis] = x0[d, axis] - x0[a, axis]
        r[5, axis] = (x1[d, axis] - x1[a, axis]) - r[4, axis]
    # Volume = (B - A) . ((C - A) x (D - A)), sorted by powers of t
    c0 = triple(r, 0, 2, 4)
    c1 = triple(r, 1, 2, 4) + triple(r, 0, 3, 4) + triple(r, 0, 2, 5)
    c2 = triple(r, 1, 3, 4) + triple(r, 1, 2, 5) + triple(r, 0, 3, 5)
    c3 = triple(r, 1, 3, 5)
    return c0, c1, c2, c3


@njit(cache=True)
def cubic(c0, c1, c2, c3, t):
    """c0 + c1 t + c2 t^2 + c3 t^3"""
    return c0 + t * (c1 + t * (c2 + t * c3))


@njit(cache=True)
def roots_in_step(c0, c1, c2, c3, out):
    """Times in [0, 1] when the cubic is 0, into out. Returns how many."""
    # Cut [0, 1] where the slope 3 c3 t^2 + 2 c2 t + c1 is 0: between two
    # cuts the cubic only goes up or down, so it has one root at most
    cuts = np.empty(4)
    cuts[0] = 0.0
    n_cuts = 1
    qa, qb, qc = 3.0 * c3, 2.0 * c2, c1
    if abs(qa) > 1e-300:
        delta = qb * qb - 4.0 * qa * qc
        if delta > 0.0:
            for sign in (-1.0, 1.0):
                t = (-qb + sign * sqrt(delta)) / (2.0 * qa)
                if 0.0 < t < 1.0:
                    cuts[n_cuts] = t
                    n_cuts += 1
    elif abs(qb) > 1e-300:
        t = -qc / qb
        if 0.0 < t < 1.0:
            cuts[n_cuts] = t
            n_cuts += 1
    cuts[n_cuts] = 1.0
    n_cuts += 1
    cuts[:n_cuts].sort()

    # A change of sign = one root, found by halving the interval
    n = 0
    for k in range(n_cuts - 1):
        low, high = cuts[k], cuts[k + 1]
        v_low = cubic(c0, c1, c2, c3, low)
        if v_low * cubic(c0, c1, c2, c3, high) > 0.0:
            continue
        for _ in range(BISECTIONS):
            middle = 0.5 * (low + high)
            if cubic(c0, c1, c2, c3, middle) * v_low > 0.0:
                low = middle
            else:
                high = middle
        out[n] = 0.5 * (low + high)
        n += 1
    return n


###############################################################################
# Do the segments really touch?
###############################################################################

@njit(cache=True)
def segment_gap(p):
    """Shortest distance between segments AB and CD (rows of p)."""
    d1 = p[1] - p[0]
    d2 = p[3] - p[2]
    r = p[0] - p[2]
    a, e = d1 @ d1, d2 @ d2
    b, c, f = d1 @ d2, d1 @ r, d2 @ r
    denominator = a * e - b * b
    # s on AB, u on CD, from 0 to 1 (Ericson, 2004, Real-Time Collision
    # Detection): closest points of the lines, then clamped to the segments
    s = 0.0
    if denominator > 1e-12:
        s = min(max((b * f - c * e) / denominator, 0.0), 1.0)
    u = (b * s + f) / e
    if u < 0.0:
        u = 0.0
        s = min(max(-c / a, 0.0), 1.0)
    elif u > 1.0:
        u = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
    gap = r + s * d1 - u * d2
    return sqrt(gap @ gap)


###############################################################################
# Count the crossings
###############################################################################

@njit(cache=True)
def times_crossed(x0, x1, a, b, c, d, r, p, roots):
    """How many times bond a-b passes through bond c-d in the step.

    r, p, roots: scratch room, (6, 3), (4, 3) and (3,).
    """
    c0, c1, c2, c3 = volume_cubic(x0, x1, a, b, c, d, r)
    beads = (a, b, c, d)
    n = 0
    for k_root in range(roots_in_step(c0, c1, c2, c3, roots)):
        # Where the 4 beads are at that time
        t = roots[k_root]
        for k in range(4):
            for axis in range(3):
                p[k, axis] = (x0[beads[k], axis]
                              + t * (x1[beads[k], axis] - x0[beads[k], axis]))
        if segment_gap(p) < CLOSE:
            n += 1
    return n


@njit(cache=True)
def count_crossings(x0, x1, bonds, found):
    """Number of bond crossings between x0 and x1.

    found (room, 2): filled with the bonds of the first crossings.
    """
    r, p, roots = np.empty((6, 3)), np.empty((4, 3)), np.empty(3)
    length = np.empty(len(bonds))
    for i in range(len(bonds)):
        length[i] = sqrt(((x0[bonds[i, 1]] - x0[bonds[i, 0]]) ** 2).sum())
    n = 0
    for i in range(len(bonds)):
        a, b = bonds[i, 0], bonds[i, 1]
        for j in range(i + 1, len(bonds)):
            c, d = bonds[j, 0], bonds[j, 1]
            # Bonds that share a bead cannot cross
            if a == c or a == d or b == c or b == d:
                continue
            # Quick test: to touch, the midpoints must be closer than the
            # two half lengths, plus MARGIN for the motion during the step
            reach = 0.5 * (length[i] + length[j]) + MARGIN
            gap2 = 0.0
            for axis in range(3):
                gap2 += (0.5 * (x0[a, axis] + x0[b, axis]
                                - x0[c, axis] - x0[d, axis])) ** 2
            if gap2 > reach * reach:
                continue
            for _ in range(times_crossed(x0, x1, a, b, c, d, r, p, roots)):
                if n < len(found):
                    found[n, 0] = i
                    found[n, 1] = j
                n += 1
    return n
