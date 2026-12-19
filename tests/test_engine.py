"""The Brownian motion is right, and a run is the same for the same seed."""

import copy

import numpy as np
import pytest

from meiozip.chains import make_chains
from meiozip.config import DEFAULTS
from meiozip.engine import Engine, brownian_move, seed_numba
from meiozip.start import make_start
from meiozip.telomeres import attached_telomeres


def make_engine(config, seed=1):
    rng = np.random.default_rng(seed)
    chains = make_chains(config, rng)
    x = make_start(config, rng)
    tethered = attached_telomeres(chains, config["telomeres"]["attached"],
                                  rng)
    return Engine(config, chains, x, tethered, seed)


def test_free_bead_msd():
    # MSD = 6 D t for a free bead in 3D
    n, D, dt, steps = 20_000, 1e5, 1e-4, 100
    x = np.zeros((n, 3))
    f = np.zeros((n, 3))
    seed_numba(1)
    for _ in range(steps):
        brownian_move(x, f, 0.0, np.sqrt(2 * D * dt), np.ones(n))
    msd = np.mean(np.sum(x ** 2, axis=1))
    assert msd == pytest.approx(6 * D * dt * steps, rel=0.03)


def test_drift_follows_the_force():
    # No noise: a bead moves by (D / kT) F dt
    x = np.zeros((1, 3))
    brownian_move(x, np.array([[1.0, 0, 0]]), 1e5 / 4.1 * 1e-4, 0.0,
                  np.ones(1))
    assert x[0, 0] == pytest.approx(1e5 / 4.1 * 1e-4)


def test_mobility_slows_a_bead():
    # D_i = mobility x D: MSD = 6 mobility D t, drift x mobility
    n, D, dt, steps, m = 20_000, 1e5, 1e-4, 100, 0.1
    x = np.zeros((n, 3))
    seed_numba(2)
    for _ in range(steps):
        brownian_move(x, np.zeros((n, 3)), 0.0, np.sqrt(2 * D * dt),
                      np.full(n, m))
    msd = np.mean(np.sum(x ** 2, axis=1))
    assert msd == pytest.approx(6 * m * D * dt * steps, rel=0.03)
    x = np.zeros((1, 3))
    brownian_move(x, np.array([[1.0, 0, 0]]), 2.0, 0.0, np.array([m]))
    assert x[0, 0] == pytest.approx(2.0 * m)


def test_only_attached_telomeres_are_slowed():
    config = copy.deepcopy(DEFAULTS)
    config["telomeres"]["mobility"] = 0.2
    engine = make_engine(config)
    slow = np.flatnonzero(engine.model.mobility < 1)
    assert np.array_equal(slow, np.sort(engine.model.tethered))
    assert np.all(engine.model.mobility[slow] == 0.2)


def test_bond_fluctuations():
    # A harmonic bond: <(d - rest)^2> close to kT / k (equipartition). In
    # 3D, d is a distance: P(d) ~ d^2 exp(-k (d - rest)^2 / 2 kT).
    # A small dt, since a finite step widens the spread (~10 % at 1e-4 s).
    config = copy.deepcopy(DEFAULTS)
    config["physics"]["dt_s"] = 1e-5
    config["chromosomes"]["beads"] = [3]
    config["start"]["shape"] = "straight"
    config["nucleus"]["radius_nm"] = 5000
    config["axis"].update(bending_kT=0.0, repulsion_pN_nm=0.0)
    config["telomeres"]["attached"] = "none"
    engine = make_engine(config)
    bonds = engine.model.bonds
    stretch = []
    for _ in range(4000):
        engine.advance(100, sc_on=False)
        x = engine.state.x
        stretch.append(np.linalg.norm(x[bonds[:, 1]] - x[bonds[:, 0]],
                                      axis=1) - 100)
    k, kT = config["axis"]["spring_pN_nm"], config["physics"]["kT_pN_nm"]
    d = np.linspace(1, 300, 3000)
    p = d ** 2 * np.exp(-k * (d - 100) ** 2 / (2 * kT))
    expected = np.sum(p * (d - 100) ** 2) / np.sum(p)
    assert np.mean(np.square(stretch)) == pytest.approx(expected, rel=0.05)


def test_same_seed_same_run():
    config = copy.deepcopy(DEFAULTS)
    config["sc"].update(kon1_per_s=50.0, kon2_per_s=50.0)

    def run(seed):
        engine = make_engine(config, seed)
        events, tension = engine.advance(5000)
        return engine.state.x.copy(), events, tension

    x1, events1, tension1 = run(1)
    x2, events2, tension2 = run(1)
    assert np.array_equal(x1, x2)
    assert np.array_equal(events1, events2)
    assert np.array_equal(tension1, tension2)
    assert not np.array_equal(x1, run(2)[0])


def test_events_bigger_than_the_buffer(monkeypatch):
    import meiozip.engine as engine_module
    monkeypatch.setattr(engine_module, "EVENTS_PER_BLOCK", 30)
    config = copy.deepcopy(DEFAULTS)
    config["sc"].update(kon1_per_s=1e3, d1_nm=1e4, d2_nm=1e4, kon2_per_s=1e3,
                        koff_end_per_s=1e3)
    engine = make_engine(config)
    events, _ = engine.advance(200)
    assert len(events) > 30
    assert engine.step == 200
    assert np.all(np.diff(events[:, 0]) >= 0)


def test_too_large_dt():
    config = copy.deepcopy(DEFAULTS)
    config["physics"]["dt_s"] = 1e-3
    with pytest.raises(ValueError, match="dt_s too large"):
        make_engine(config)
