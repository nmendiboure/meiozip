"""The synaptonemal complex (SC) as a 1D zipper over the SC pairs.

An SC pair (bead i of A, bead i of B) is open or closed. Each step:
- an open DSB pair closer than d1 closes at rate kon1: a pioneer link
- an open pair next to a closed one, closer than d2, closes at rate kon2
  (x gap_bonus if both neighbours are closed: it fills a gap)
- a closed pair opens at rate koff_end at the end of a closed stretch,
  koff_inner inside it; the tension of its link speeds this up (Bell)
- a pioneer link closed for mature_s becomes permanent
Every rate k becomes a chance p = 1 - exp(-k dt) for this step. All
pairs are decided from the state at the start of the step, so the
order of the loop does not matter.
"""

from math import exp
from typing import NamedTuple

import numpy as np
from numba import njit

from meiozip.forces import distance

PIONEER, ZIP, UNZIP, MATURE = 1, 2, 3, 4   # event codes
EVENT_NAMES = ["", "pioneer", "zip", "unzip", "mature"]


class ZipperParams(NamedTuple):
    kT: float               # pN nm
    d1: float               # nm
    kon1: float             # 1/s
    d2: float               # nm
    kon2: float             # 1/s
    gap_bonus: float
    koff_end: float         # 1/s
    koff_inner: float       # 1/s
    bell_x: float           # nm
    sc_k: float             # pN/nm, spring of a closed pair
    sc_rest: float          # nm
    mature_steps: int       # -1 = never
    interference: bool
    interference_x: float   # nm


def make_zipper_params(config):
    sc = config["sc"]
    dt = config["physics"]["dt_s"]
    mature = -1 if sc["mature_s"] is None else round(sc["mature_s"] / dt)
    return ZipperParams(
        kT=float(config["physics"]["kT_pN_nm"]),
        d1=float(sc["d1_nm"]),
        kon1=float(sc["kon1_per_s"]),
        d2=float(sc["d2_nm"]),
        kon2=float(sc["kon2_per_s"]),
        gap_bonus=float(sc["gap_bonus"]),
        koff_end=float(sc["koff_end_per_s"]),
        koff_inner=float(sc["koff_inner_per_s"]),
        bell_x=float(sc["bell_x_nm"]),
        sc_k=float(sc["spring_pN_nm"]),
        sc_rest=float(sc["link_nm"]),
        mature_steps=int(mature),
        interference=bool(config["interference"]["enabled"]),
        interference_x=float(config["interference"]["bell_x_nm"]),
    )


def sc_neighbours(chains):
    """The SC pairs left and right of each SC pair; -1 past a chromosome end."""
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
    """Mean tension of the axis bonds touching each SC pair, pN."""
    total = np.zeros(n_beads)
    count = np.zeros(n_beads)
    for n in range(len(bonds)):
        for end in range(2):
            total[bonds[n, end]] += tension[n]
            count[bonds[n, end]] += 1
    for k in range(len(sc_pairs)):
        a, b = sc_pairs[k, 0], sc_pairs[k, 1]
        out[k] = (total[a] + total[b]) / (count[a] + count[b])


@njit(cache=True)
def chance(rate, dt):
    """Chance that an event of this rate (1/s) happens during dt."""
    return 1.0 - exp(-rate * dt)


@njit(cache=True)
def update_zipper(x, sc_pairs, sc_dsb, left, right, axis_tension,
                  closed, permanent, pioneer, closed_steps, params, dt, step,
                  events):
    """One step of the zipper. Changes closed, permanent, pioneer, closed_steps.

    axis_tension: per SC pair, from pair_axis_tension (used for interference)
    events (n_pairs, 3): filled with (step, SC pair, code)
    Returns the number of events written.
    """
    p = params
    was = closed.copy()
    n_events = 0
    for k in range(len(sc_pairs)):
        a, b = sc_pairs[k, 0], sc_pairs[k, 1]
        closed_left = left[k] >= 0 and was[left[k]]
        closed_right = right[k] >= 0 and was[right[k]]
        code = 0

        if was[k]:
            if permanent[k]:
                continue
            closed_steps[k] += 1
            if pioneer[k] and 0 <= p.mature_steps <= closed_steps[k]:
                permanent[k] = True
                code = MATURE
            else:
                koff = p.koff_inner if closed_left and closed_right else p.koff_end
                if koff > 0.0:
                    # Bell law: koff(T) = koff0 exp(T x / kT)
                    # (T: tension of the SC link, pN, > 0 when stretched;
                    # x: distance to the transition, nm; kT: thermal energy)
                    t = p.sc_k * (distance(x, a, b) - p.sc_rest)
                    koff *= exp(t * p.bell_x / p.kT)
                if np.random.random() < chance(koff, dt):
                    closed[k] = False
                    pioneer[k] = False
                    closed_steps[k] = 0
                    code = UNZIP
        else:
            d = distance(x, a, b)
            kon_pioneer = 0.0
            if sc_dsb[k] and d < p.d1:
                kon_pioneer = p.kon1
                if p.interference:
                    # kon1(T) = kon1 exp(-T x / kT)
                    # (T: mean axis tension around the DSB, pN; x > 0: a
                    # stretched axis slows the pioneer link, x < 0: speeds it)
                    kon_pioneer *= exp(-axis_tension[k] * p.interference_x
                                       / p.kT)
            kon_zip = 0.0
            if (closed_left or closed_right) and d < p.d2:
                kon_zip = p.kon2
                if closed_left and closed_right:
                    kon_zip *= p.gap_bonus
            kon = kon_pioneer + kon_zip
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
