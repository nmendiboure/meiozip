"""Which telomeres are attached, and the RTM kicks."""

import copy
from math import exp

import numpy as np
import pytest
from numba import njit

from meiozip.chains import TELOMERE, make_chains
from meiozip.config import DEFAULTS
from meiozip.telomeres import add_rtm, attached_telomeres


@njit
def seed_numba(seed):
    np.random.seed(seed)


def chains_of(beads=(10, 8), circular=False):
    config = copy.deepcopy(DEFAULTS)
    config["chromosomes"]["n_beads"] = list(beads)
    config["chromosomes"]["circular"] = circular
    return make_chains(config, np.random.default_rng(1))


@pytest.mark.parametrize("attached, count", [("both", 8), ("one", 4),
                                             ("none", 0)])
def test_attached(attached, count):
    chains = chains_of()
    beads = attached_telomeres(chains, attached, np.random.default_rng(1))
    assert len(beads) == count
    assert np.all(chains.bead_type[beads] == TELOMERE)
    assert len(np.unique(chains.chain[beads])) == min(count, 4)


def test_rings_have_no_telomeres():
    chains = chains_of(circular=True)
    assert len(attached_telomeres(chains, "both", None)) == 0


def on_sphere(n, radius=950.0):
    x = np.random.default_rng(3).normal(size=(n, 3))
    return radius * x / np.linalg.norm(x, axis=1)[:, None]


@pytest.mark.parametrize("dt", [0.01, 0.1])
def test_kicks_follow_the_rate_whatever_dt(dt):
    # After 1 s, a share 1 - exp(-rate * 1 s) of the telomeres was kicked
    n, rate = 20_000, 0.5
    x = on_sphere(n)
    kick_dir = np.zeros((n, 3))
    kick_left = np.zeros(n, np.int64)
    f = np.zeros((n, 3))
    seed_numba(1)
    for _ in range(round(1 / dt)):
        add_rtm(x, np.arange(n), kick_dir, kick_left, rate, 0.02, 10_000,
                dt, f)
    kicked = np.mean(kick_left > 0)
    assert abs(kicked - (1 - exp(-rate))) < 0.015


def test_kick_is_along_the_envelope():
    n, force, steps, dt = 100, 0.02, 5, 0.1
    x = on_sphere(n)
    kick_dir = np.zeros((n, 3))
    kick_left = np.zeros(n, np.int64)
    f = np.zeros((n, 3))
    seed_numba(2)
    add_rtm(x, np.arange(n), kick_dir, kick_left, 1e6, force, steps,
            dt, f)  # huge rate: all start at once
    np.testing.assert_allclose(np.linalg.norm(f, axis=1), force)
    np.testing.assert_allclose(np.sum(f * x, axis=1), 0, atol=1e-12)
    # The push lasts 5 steps, then stops (rate 0: no new kick)
    for _ in range(4):
        f[:] = 0
        add_rtm(x, np.arange(n), kick_dir, kick_left, 0.0, force, steps,
                dt, f)
    assert np.all(np.linalg.norm(f, axis=1) > 0)
    f[:] = 0
    add_rtm(x, np.arange(n), kick_dir, kick_left, 0.0, force, steps, dt, f)
    np.testing.assert_allclose(f, 0)
