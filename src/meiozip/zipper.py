"""The synaptonemal complex (SC): a zipper that closes pair by pair.

An SC pair is bead i of homolog A facing bead i of homolog B. It is open
or closed. Reduced units, as in the engine (see units.py).
"""

from math import exp
from typing import NamedTuple

import numpy as np
from numba import njit

from meiozip.forces import distance

PIONEER, ZIP, UNZIP, PERMANENT = 1, 2, 3, 4   # event codes
EVENT_NAMES = ["", "pioneer", "zip", "unzip", "permanent"]


###############################################################################
# Parameters
###############################################################################

class ZipperParams(NamedTuple):
    d1: float           # reach of a pioneer link, sigma
    kon1: float         # rate of a pioneer link, 1 / tau
    d2: float           # reach of zippering, sigma
    kon2: float         # rate of zippering, 1 / tau
    f_gap: float        # kon2 factor when filling a gap
    koff1: float        # opening rate at the end of a stretch, 1 / tau
    koff2: float        # opening rate inside a stretch, 1 / tau
    xbell_off: float    # Bell length of koff1 and koff2, sigma
    sc_k: float         # link stiffness, kT / sigma^2
    sc_l0: float        # link rest length, sigma
    perm_steps: int     # steps before a pioneer is permanent, -1 = never
    interference: bool  # axis tension changes kon1
    xbell_on: float     # Bell length of kon1, sigma


def make_zipper_params(config, units):
    """The SC section of the config, in reduced units."""
    sc = config["sc"]
    dt = config["physics"]["dt"]   # tau
    perm_steps = (-1 if sc["t_perm"] is None
                  else round(units.time(sc["t_perm"]) / dt))
    return ZipperParams(
        d1=units.length(sc["d1"]),
        kon1=units.rate(sc["kon1"]),
        d2=units.length(sc["d2"]),
        kon2=units.rate(sc["kon2"]),
        f_gap=float(sc["f_gap"]),
        koff1=units.rate(sc["koff1"]),
        koff2=units.rate(sc["koff2"]),
        xbell_off=units.length(sc["xbell_off"]),
        sc_k=units.stiffness(sc["k"]),
        sc_l0=units.length(sc["l0"]),
        perm_steps=int(perm_steps),
        interference=bool(config["interference"]["enabled"]),
        xbell_on=units.length(config["interference"]["xbell_on"]),
    )


###############################################################################
# Around each SC pair: its neighbours, the tension of the axes
###############################################################################

def sc_neighbours(chains):
    """The SC pairs left and right of each SC pair, -1 past an end."""
    a = chains.sc_pairs[:, 0]
    pair = chains.pair[a]
    position = chains.position[a]
    n = len(a)
    left = np.arange(n) - 1
    right = np.arange(n) + 1
    first = position == 0
    last = np.append(pair[1:] != pair[:-1], True)
    if chains.circular:
        # A ring has no end: the first and last pairs are neighbours
        left[first] = np.flatnonzero(last)
        right[last] = np.flatnonzero(first)
    else:
        left[first] = -1
        right[last] = -1
    return left.astype(np.int64), right.astype(np.int64)


@njit(cache=True)
def pair_axis_tension(tension, bonds, sc_pairs, n_beads, out):
    """Mean tension of the axis bonds touching each SC pair, into out."""
    # Add up the bonds touching each bead...
    total = np.zeros(n_beads)
    count = np.zeros(n_beads)
    for n in range(len(bonds)):
        for end in range(2):
            total[bonds[n, end]] += tension[n]
            count[bonds[n, end]] += 1
    # ...then average over the two beads of each pair
    for k in range(len(sc_pairs)):
        a, b = sc_pairs[k, 0], sc_pairs[k, 1]
        out[k] = (total[a] + total[b]) / (count[a] + count[b])


###############################################################################
# Rates of one SC pair, its two beads at distance d
###############################################################################

@njit(cache=True)
def pioneer_rate(d, has_dsb, axis_tension, p):
    """An open pair with a DSB, closer than d1, closes at kon1."""
    if not has_dsb or d >= p.d1:
        return 0.0
    if not p.interference:
        return p.kon1
    # Interference: kon1(T) = kon1 exp(-T x / kT)
    # (T: axis tension around the DSB; x: xbell_on; kT = 1 here)
    # x > 0: a stretched axis slows the pioneer link, x < 0: speeds it
    return p.kon1 * exp(-axis_tension * p.xbell_on)


@njit(cache=True)
def zip_rate(d, closed_left, closed_right, p):
    """An open pair next to a closed one, closer than d2, closes at kon2."""
    if not (closed_left or closed_right) or d >= p.d2:
        return 0.0
    if closed_left and closed_right:
        return p.kon2 * p.f_gap   # fills a gap
    return p.kon2


@njit(cache=True)
def open_rate(d, closed_left, closed_right, p):
    """A closed pair opens at koff1 (end of a stretch) or koff2 (inside)."""
    koff = p.koff2 if closed_left and closed_right else p.koff1
    # Bell law, a stretched link opens faster: koff(T) = koff exp(T x / kT)
    # (T: tension of the link, > 0 if stretched; x: xbell_off; kT = 1 here)
    tension = p.sc_k * (d - p.sc_l0)
    return koff * exp(tension * p.xbell_off) if koff > 0.0 else 0.0


@njit(cache=True)
def chance(rate, dt):
    """Chance that an event of this rate happens during dt."""
    return 1.0 - exp(-rate * dt)


###############################################################################
# One step of the zipper
###############################################################################

@njit(cache=True)
def update_zipper(x, sc_pairs, sc_dsb, left, right, axis_tension,
                  closed, permanent, pioneer, closed_steps, params, dt, step,
                  events):
    """Open and close the SC pairs. Changes closed, permanent, pioneer and
    closed_steps.

    axis_tension: tension around each SC pair (used by interference)
    events: filled with (step, SC pair, code). Returns how many.
    """
    p = params
    # Decide from the state at the start of the step: the order of the
    # loop does not matter
    was = closed.copy()
    n_events = 0
    for k in range(len(sc_pairs)):
        if permanent[k]:
            continue
        d = distance(x, sc_pairs[k, 0], sc_pairs[k, 1])
        closed_left = left[k] >= 0 and was[left[k]]
        closed_right = right[k] >= 0 and was[right[k]]
        code = 0   # no event

        if was[k]:
            closed_steps[k] += 1
            if pioneer[k] and 0 <= p.perm_steps <= closed_steps[k]:
                permanent[k] = True
                code = PERMANENT
            else:
                koff = open_rate(d, closed_left, closed_right, p)
                if np.random.random() < chance(koff, dt):
                    closed[k] = False
                    pioneer[k] = False
                    closed_steps[k] = 0
                    code = UNZIP
        else:
            kon_pioneer = pioneer_rate(d, sc_dsb[k], axis_tension[k], p)
            kon = kon_pioneer + zip_rate(d, closed_left, closed_right, p)
            if kon > 0.0 and np.random.random() < chance(kon, dt):
                closed[k] = True
                closed_steps[k] = 0
                # Both ways may be open: pick one in proportion to its rate
                pioneer[k] = np.random.random() * kon < kon_pioneer
                code = PIONEER if pioneer[k] else ZIP

        if code > 0:
            events[n_events, 0] = step
            events[n_events, 1] = k
            events[n_events, 2] = code
            n_events += 1
    return n_events
