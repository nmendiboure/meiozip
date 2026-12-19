"""Telomeres on the envelope, and their rapid movements (RTM).

RTM: actin cables outside the nucleus drag the attached telomeres along
the envelope (Koszul et al., 2008, Cell). Here, each attached telomere
starts a kick at a random time, then is pushed for a while in one
direction, along the envelope.
"""

from math import exp, sqrt

import numpy as np
from numba import njit

from meiozip.chains import TELOMERE


def attached_telomeres(chains, attached, rng):
    """Beads held on the envelope: both ends, one (drawn by rng) or none."""
    if attached == "none" or chains.circular:
        return np.zeros(0, np.int64)
    telomeres = []
    for c in np.unique(chains.chain):
        ends = np.flatnonzero((chains.chain == c)
                              & (chains.bead_type == TELOMERE))
        if attached == "both":
            telomeres.extend(ends)
        else:
            telomeres.append(rng.choice(ends))
    return np.array(telomeres, np.int64)


@njit(cache=True)
def add_rtm(x, tethered, kick_dir, kick_left, rate, force, kick_steps, dt,
            f):
    """Start, push and stop the RTM kicks. Changes kick_dir and kick_left.

    kick_dir (n, 3): direction of each telomere's kick
    kick_left (n): steps left to the kick, 0 = no kick
    kick_steps: steps of a kick (duration / dt, counted in steps so that
    rounding errors cannot make it one step longer)
    A kick starts with p = 1 - exp(-rate dt)
    (rate: kicks per unit time; p does not depend on dt for small dt,
    the mean waiting time is 1 / rate). Reduced units, as in the
    engine: rate in 1 / tau, force in kT / sigma, dt in tau.
    """
    p_start = 1.0 - exp(-rate * dt)
    for t in range(len(tethered)):
        i = tethered[t]
        if kick_left[t] == 0 and np.random.random() < p_start:
            for axis in range(3):
                kick_dir[t, axis] = np.random.normal()
            kick_left[t] = kick_steps
        if kick_left[t] == 0:
            continue

        # Keep the push along the envelope: remove its part along the radius
        r2 = x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2
        outward = 0.0
        for axis in range(3):
            outward += kick_dir[t, axis] * x[i, axis] / r2
        size = 0.0
        for axis in range(3):
            kick_dir[t, axis] -= outward * x[i, axis]
            size += kick_dir[t, axis] ** 2
        size = sqrt(size)
        for axis in range(3):
            kick_dir[t, axis] /= size
            f[i, axis] += force * kick_dir[t, axis]
        kick_left[t] -= 1
