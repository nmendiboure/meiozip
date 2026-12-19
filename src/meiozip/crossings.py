"""Detect axis bonds passing through each other during one step.

Two bonds AB and CD cross when, as the beads move, the segments touch.
During a step each bead moves in a straight line, so at time t in
[0, 1] (fraction of the step) the 4 beads are at x0 + t (x1 - x0).
The segments can only touch when the 4 beads are in one plane:

    V(t) = (B - A) . ((C - A) x (D - A)) = 0

(V: six times the signed volume of the tetrahedron ABCD). V(t) is a
polynomial of degree 3 in t: find all its roots t* in [0, 1], then
check that the segments really meet there, not their extensions.
"""

from math import sqrt

import numpy as np
from numba import njit

BISECTIONS = 40
CLOSE = 1.0e-3   # sigma: segments this close at t* touch (V = 0 there)
MARGIN = 0.5     # sigma: more than a step can move a midpoint (0.2)


@njit(cache=True)
def triple(r, i, j, k):
    """r[i] . (r[j] x r[k]) for rows i, j, k of r."""
    return (r[i, 0] * (r[j, 1] * r[k, 2] - r[j, 2] * r[k, 1])
            + r[i, 1] * (r[j, 2] * r[k, 0] - r[j, 0] * r[k, 2])
            + r[i, 2] * (r[j, 0] * r[k, 1] - r[j, 1] * r[k, 0]))


@njit(cache=True)
def volume_polynomial(x0, x1, a, b, c, d, r):
    """V(t) = c0 + c1 t + c2 t^2 + c3 t^3. Returns (c0, c1, c2, c3).

    With u = B - A, v = C - A, w = D - A, each u(t) = u0 + t u1 (u0 at
    the start of the step, u1 its change over the step), and the same
    for v and w. r is scratch room: rows u0, u1, v0, v1, w0, w1.
    """
    for axis in range(3):
        r[0, axis] = x0[b, axis] - x0[a, axis]
        r[1, axis] = (x1[b, axis] - x1[a, axis]) - r[0, axis]
        r[2, axis] = x0[c, axis] - x0[a, axis]
        r[3, axis] = (x1[c, axis] - x1[a, axis]) - r[2, axis]
        r[4, axis] = x0[d, axis] - x0[a, axis]
        r[5, axis] = (x1[d, axis] - x1[a, axis]) - r[4, axis]
    c0 = triple(r, 0, 2, 4)
    c1 = triple(r, 1, 2, 4) + triple(r, 0, 3, 4) + triple(r, 0, 2, 5)
    c2 = triple(r, 1, 3, 4) + triple(r, 1, 2, 5) + triple(r, 0, 3, 5)
    c3 = triple(r, 1, 3, 5)
    return c0, c1, c2, c3


@njit(cache=True)
def cubic(c0, c1, c2, c3, t):
    return c0 + t * (c1 + t * (c2 + t * c3))


@njit(cache=True)
def roots_in_step(c0, c1, c2, c3, out):
    """Roots of the cubic in [0, 1], written to out. Returns how many.

    The cubic is monotone between the roots of its slope
    3 c3 t^2 + 2 c2 t + c1: [0, 1] is cut there, and each piece with a
    sign change holds one root, found by bisection.
    """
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


@njit(cache=True)
def times_crossed(x0, x1, a, b, c, d, r, p, roots):
    """How many times bond a-b passes through bond c-d during the step.

    r, p, roots: scratch room, (6, 3), (4, 3) and (3,).
    """
    c0, c1, c2, c3 = volume_polynomial(x0, x1, a, b, c, d, r)
    beads = (a, b, c, d)
    n = 0
    for k_root in range(roots_in_step(c0, c1, c2, c3, roots)):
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

    found (room, 2): the bond pairs of the first crossings are written here.
    Bonds sharing a bead are skipped: they cannot pass through each other.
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
