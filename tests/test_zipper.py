"""The SC zipper: who closes, who opens, at which rate."""

import copy
from math import exp

import numpy as np
import pytest
from numba import njit

from meiozip.chains import make_chains
from meiozip.config import DEFAULTS
from meiozip.units import make_units
from meiozip.zipper import (
    MATURE, PIONEER, UNZIP, ZIP, make_zipper_params, pair_axis_tension,
    sc_neighbours, update_zipper,
)


@njit
def seed_numba(seed):
    np.random.seed(seed)


UNITS = make_units(DEFAULTS)   # b = 100 nm, tau = 0.4 s


class Line:
    """n SC pairs side by side: A along x, B at `gap` nm from A.

    Positions in sigma (1 = 100 nm), as in the engine.
    """

    def __init__(self, n, gap=50.0, isolated=False, **sc):
        config = copy.deepcopy(DEFAULTS)
        # 0.01 s, as in step(): t_mature is counted in steps
        config["physics"]["dt"] = UNITS.time(0.01)
        config["sc"].update(kon1=0.0, kon2=0.0, koff_end=0.0, koff_in=0.0)
        config["sc"].update(sc)
        self.config = config
        self.params = make_zipper_params(config, UNITS)
        self.x = np.zeros((2 * n, 3))
        self.x[:n, 0] = self.x[n:, 0] = np.arange(n) * 1.0
        self.x[n:, 1] = UNITS.length(gap)
        self.sc_pairs = np.stack([np.arange(n), np.arange(n, 2 * n)], 1)
        self.sc_dsb = np.zeros(n, bool)
        if isolated:   # no neighbours: every pair on its own
            self.left = self.right = np.full(n, -1)
        else:
            self.left, self.right = np.arange(n) - 1, np.arange(n) + 1
            self.right[-1] = -1
        self.tension = np.zeros(n)
        self.closed = np.zeros(n, bool)
        self.permanent = np.zeros(n, bool)
        self.pioneer = np.zeros(n, bool)
        self.closed_steps = np.zeros(n, np.int64)
        self.events = np.zeros((n, 3), np.int64)

    def step(self, dt=0.01, step=0):
        """One step of dt seconds."""
        n = update_zipper(self.x, self.sc_pairs, self.sc_dsb, self.left,
                          self.right, self.tension, self.closed,
                          self.permanent, self.pioneer, self.closed_steps,
                          self.params, UNITS.time(dt), step, self.events)
        return self.events[:n].copy()


def test_pioneer_only_at_close_dsb():
    line = Line(10, kon1=1e9)
    line.sc_dsb[[2, 7]] = True
    line.x[10 + 7, 1] = 5.0  # pair 7 too far apart (500 > d1 = 200 nm)
    events = line.step(step=5)
    assert np.flatnonzero(line.closed).tolist() == [2]
    assert events.tolist() == [[5, 2, PIONEER]]
    assert line.pioneer[2]


@pytest.mark.parametrize("dt", [0.001, 0.01, 0.1])
def test_pioneer_rate_whatever_dt(dt):
    # After 1 s, a share 1 - exp(-kon1 * 1 s) of the DSB pairs is closed
    n, kon1 = 20_000, 0.7
    line = Line(n, isolated=True, kon1=kon1)
    line.sc_dsb[:] = True
    seed_numba(1)
    for _ in range(round(1 / dt)):
        line.step(dt)
    assert abs(line.closed.mean() - (1 - exp(-kon1))) < 0.015


def test_zipping_spreads_one_pair_per_step():
    line = Line(21, kon2=1e9)
    line.closed[10] = True
    for steps in range(1, 6):
        events = line.step()
        assert np.all(events[:, 2] == ZIP)
        assert np.flatnonzero(line.closed).tolist() == list(
            range(10 - steps, 11 + steps))


def test_zipping_needs_d2():
    line = Line(3, gap=180.0, kon2=1e9)  # d1 = 200 > 180 > d2 = 150
    line.closed[1] = True
    line.step()
    assert line.closed.tolist() == [False, True, False]


def test_only_ends_open_when_koff_inner_is_0():
    line = Line(10, koff_end=1e9)
    line.closed[:] = True
    events = line.step()
    assert np.flatnonzero(~line.closed).tolist() == [0, 9]
    assert np.all(events[:, 2] == UNZIP)


def test_bell_law():
    # Each isolated link stretched to tension T: koff x exp(T x / kT)
    n, koff, dt = 20_000, 1.0, 0.1
    line = Line(n, isolated=True, koff_end=koff)
    params = line.params
    tension = UNITS.force(4.1)   # 4.1 pN, in kT / sigma
    line.x[n:, 1] = params.sc_rest + tension / params.sc_k
    line.closed[:] = True
    seed_numba(2)
    line.step(dt)
    # x = 1 nm: T x / kT = 4.1 pN nm / 4.1 pN nm = 1
    expected = 1 - exp(-koff * exp(1.0) * dt)
    assert abs((~line.closed).mean() - expected) < 0.015


def test_pioneer_matures_then_stays():
    line = Line(3, kon1=1e9, koff_end=1e-9, t_mature=0.03)
    line.sc_dsb[1] = True
    line.step()                     # pioneer link
    codes = [line.step()[:, 2].tolist() for _ in range(3)]
    assert codes == [[], [], [MATURE]]
    assert line.permanent[1]
    line.params = line.params._replace(koff_end=1e9)
    line.step()
    assert line.closed[1]


def test_interference_slows_the_pioneer():
    n, kon1, dt = 20_000, 1.0, 0.1
    line = Line(n, isolated=True, kon1=kon1)
    line.params = line.params._replace(interference=True,
                                       interference_x=UNITS.length(1.0))
    line.sc_dsb[:] = True
    line.tension[:] = UNITS.force(4.1)   # stretched axis: 4.1 pN
    seed_numba(3)
    line.step(dt)
    expected = 1 - exp(-kon1 * exp(-1.0) * dt)
    assert abs(line.closed.mean() - expected) < 0.01


def test_neighbours_and_axis_tension():
    config = copy.deepcopy(DEFAULTS)
    config["chromosomes"]["beads"] = [4, 3]
    chains = make_chains(config, np.random.default_rng(1))
    left, right = sc_neighbours(chains)
    assert left.tolist() == [-1, 0, 1, 2, -1, 4, 5]
    assert right.tolist() == [1, 2, 3, -1, 5, 6, -1]

    config["chromosomes"]["circular"] = True
    rings = make_chains(config, np.random.default_rng(1))
    left, right = sc_neighbours(rings)
    assert left.tolist() == [3, 0, 1, 2, 6, 4, 5]
    assert right.tolist() == [1, 2, 3, 0, 5, 6, 4]

    tension = np.arange(len(chains.bonds), dtype=float)
    out = np.zeros(len(chains.sc_pairs))
    pair_axis_tension(tension, chains.bonds, chains.sc_pairs,
                      len(chains.chain), out)
    # SC pair 1 = bead 1 of A (bonds 0, 1) and bead 1 of B (bonds 3, 4)
    assert out[1] == pytest.approx((0 + 1 + 3 + 4) / 4)
