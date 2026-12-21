"""The Brownian motion is right, and a run is the same for the same seed."""

import copy

import numpy as np
import pytest

from meiozip.chains import make_chains
from meiozip.config import DEFAULTS
from meiozip.engine import (
    Engine, euler_move, leimkuhler_matthews_move, seed_numba,
)
from meiozip.forces import fene, wca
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
    # MSD = 6 D t for a free bead in 3D; D = 1 in reduced units
    n, dt, steps = 20_000, 1e-4, 100
    x = np.zeros((n, 3))
    f = np.zeros((n, 3))
    seed_numba(1)
    for _ in range(steps):
        euler_move(x, f, dt, np.sqrt(2 * dt), np.ones(n))
    msd = np.mean(np.sum(x ** 2, axis=1))
    assert msd == pytest.approx(6 * dt * steps, rel=0.03)


def test_drift_follows_the_force():
    # No noise: a bead moves by m F dt (reduced units, D / kT = 1)
    x = np.zeros((2, 3))
    euler_move(x, np.array([[100.0, 0, 0], [100.0, 0, 0]]), 1e-4, 0.0,
                  np.array([1.0, 0.1]))
    np.testing.assert_allclose(x[:, 0], [1e-2, 1e-3])


def test_mobility_slows_a_bead():
    # D_i = mobility x D: MSD = 6 mobility t
    n, dt, steps, m = 20_000, 1e-4, 100, 0.1
    x = np.zeros((n, 3))
    seed_numba(2)
    for _ in range(steps):
        euler_move(x, np.zeros((n, 3)), dt, np.sqrt(2 * dt),
                      np.full(n, m))
    msd = np.mean(np.sum(x ** 2, axis=1))
    assert msd == pytest.approx(6 * m * dt * steps, rel=0.03)


def test_too_long_step_stops_the_run():
    x = np.zeros((1, 3))
    with pytest.raises(ValueError, match="MAX_STEP"):
        euler_move(x, np.array([[1e4, 0, 0]]), 1e-4, 0.0, np.ones(1))


def test_telomeres_stay_on_the_envelope():
    config = copy.deepcopy(DEFAULTS)
    engine = make_engine(config)
    engine.advance(20_000, sc_on=False)   # 1 s, with RTM kicks
    r = np.linalg.norm(engine.positions_nm[engine.model.tethered], axis=1)
    np.testing.assert_allclose(r, config["nucleus"]["R"] - 50)


def test_only_attached_telomeres_are_slowed():
    config = copy.deepcopy(DEFAULTS)
    config["telomeres"]["mobility"] = 0.2
    engine = make_engine(config)
    slow = np.flatnonzero(engine.model.mobility < 1)
    assert np.array_equal(slow, np.sort(engine.model.tethered))
    assert np.all(engine.model.mobility[slow] == 0.2)


def test_leimkuhler_matthews_free_bead_msd():
    # Same diffusion as Euler: MSD = 6 D t, D = 1 in reduced units
    n, dt, steps = 20_000, 1e-4, 100
    x = np.zeros((n, 3))
    seed_numba(3)
    xi = np.random.default_rng(3).normal(size=(n, 3))
    for _ in range(steps):
        leimkuhler_matthews_move(x, np.zeros((n, 3)), dt, np.sqrt(2 * dt),
                                 np.ones(n), xi)
    msd = np.mean(np.sum(x ** 2, axis=1))
    assert msd == pytest.approx(6 * dt * steps, rel=0.03)


def test_leimkuhler_matthews_drift_follows_the_force():
    x = np.zeros((2, 3))
    leimkuhler_matthews_move(x, np.array([[100.0, 0, 0], [100.0, 0, 0]]),
                             1e-4, 0.0, np.array([1.0, 0.1]), np.zeros((2, 3)))
    np.testing.assert_allclose(x[:, 0], [1e-2, 1e-3])


@pytest.mark.parametrize("integrator, widest", [
    ("euler", 1.12),                 # +9 % at dt = 1.25e-4
    ("leimkuhler_matthews", 1.02),   # +0.3 %
])
def test_bond_length_follows_boltzmann(integrator, widest):
    # A free chain: P(d) ~ d^2 exp(-E(d) / kT), E = FENE + WCA. With
    # dt = physics.dt, the mean is right; the step widens the spread a
    # little with Euler, hardly at all with Leimkuhler-Matthews.
    config = copy.deepcopy(DEFAULTS)
    config["physics"]["integrator"] = integrator
    config["chromosomes"]["n_beads"] = [3]
    config["start"]["shape"] = "walk"
    config["nucleus"]["R"] = 5000
    config["axis"]["kappa"] = 0.0
    config["telomeres"]["attached"] = "none"
    engine = make_engine(config)
    bonds = engine.model.bonds
    lengths = []
    for _ in range(4000):
        engine.advance(100, sc_on=False)
        x = engine.state.x
        lengths.append(np.linalg.norm(x[bonds[:, 1]] - x[bonds[:, 0]],
                                      axis=1))
    lengths = np.concatenate(lengths)
    k, lmax = config["axis"]["k"], config["axis"]["lmax"]
    d = np.linspace(0.8, 0.999 * lmax, 5000)
    energy = np.array([fene(v, k, lmax)[0] + wca(v)[0] for v in d])
    p = d ** 2 * np.exp(-(energy - energy.min()))
    mean = np.sum(p * d) / np.sum(p)
    spread = np.sqrt(np.sum(p * (d - mean) ** 2) / np.sum(p))
    assert lengths.mean() == pytest.approx(mean, rel=0.003)
    assert 0.98 * spread < lengths.std() < widest * spread


def test_same_seed_same_run():
    config = copy.deepcopy(DEFAULTS)
    config["sc"].update(kon1=50.0, kon2=50.0)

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
    config["sc"].update(kon1=1e3, d1=1e4, d2=1e4, kon2=1e3,
                        koff1=1e3)
    engine = make_engine(config)
    events, _ = engine.advance(2000)
    assert len(events) > 30
    assert engine.step == 2000
    assert np.all(np.diff(events[:, 0]) >= 0)


def test_too_large_dt():
    config = copy.deepcopy(DEFAULTS)
    config["physics"]["dt"] = 1e-3   # tau
    with pytest.raises(ValueError, match="physics.dt too large"):
        make_engine(config)


def test_held_telomeres_do_not_move():
    engine = make_engine(copy.deepcopy(DEFAULTS))
    tethered = engine.model.tethered
    before = engine.state.x[tethered].copy()
    engine.advance(2000, sc_on=False, hold=True)
    # Only rounding errors of the put-back on the sphere
    np.testing.assert_allclose(engine.state.x[tethered], before, atol=1e-12)
    assert np.all(engine.state.kick_left == 0)   # no RTM kick
    engine.advance(2000, sc_on=False)
    assert not np.array_equal(engine.state.x[tethered], before)
