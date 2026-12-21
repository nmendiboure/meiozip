"""Telomeres on the envelope, and their rapid movements (RTM).

RTM: actin cables outside the nucleus drag the telomeres along the
envelope (Koszul et al., 2008, Cell). Here, random kicks.
"""

from math import exp, sqrt

import numpy as np
from numba import njit

from meiozip.chains import TELOMERE


def attached_telomeres(chains, attached, rng):
    """Beads held on the envelope: both ends, one at random, or none."""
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
    """Push the telomeres being kicked, and start new kicks at random.

    kick_dir (n, 3): direction of each telomere's kick
    kick_left (n): steps left to the kick, 0 = no kick
    """
    # Chance that a kick starts during this step
    p_start = 1.0 - exp(-rate * dt)
    for t in range(len(tethered)):
        i = tethered[t]

        # Start a kick, in a random direction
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

        # Push
        for axis in range(3):
            kick_dir[t, axis] /= size
            f[i, axis] += force * kick_dir[t, axis]
        kick_left[t] -= 1
