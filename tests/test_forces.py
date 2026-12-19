"""The forces are minus the slope of the energy, and the tension is right."""

import copy

import numpy as np
import pytest

from meiozip.chains import make_chains
from meiozip.config import DEFAULTS
from meiozip.forces import (
    add_repulsion, compute_forces, make_neighbours, make_params,
    update_neighbours,
)


def small_cell(beads=6, closed=(1, 3)):
    config = copy.deepcopy(DEFAULTS)
    config["chromosomes"]["beads"] = [beads]
    config["nucleus"]["radius_nm"] = 300  # small, so that the wall acts
    chains = make_chains(config, np.random.default_rng(1))
    sc_closed = np.zeros(len(chains.sc_pairs), bool)
    sc_closed[list(closed)] = True
    tethered = np.array([0, beads - 1], np.int64)  # both ends of homolog A
    return config, chains, sc_closed, tethered


def forces(x, config, chains, sc_closed, tethered):
    f = np.zeros_like(x)
    tension = np.zeros(len(chains.bonds))
    energy = compute_forces(x, chains.bonds, chains.angles, tethered,
                            chains.sc_pairs, sc_closed, make_params(config),
                            make_neighbours(len(x)), f, tension)
    return energy, f, tension


def test_force_is_minus_slope_of_energy():
    config, chains, sc_closed, tethered = small_cell()
    x = np.random.default_rng(2).normal(scale=150, size=(12, 3))
    _, f, _ = forces(x, config, chains, sc_closed, tethered)

    h = 1e-4  # nm
    slope = np.zeros_like(x)
    for i in range(len(x)):
        for axis in range(3):
            up, down = x.copy(), x.copy()
            up[i, axis] += h
            down[i, axis] -= h
            e_up = forces(up, config, chains, sc_closed, tethered)[0]
            e_down = forces(down, config, chains, sc_closed, tethered)[0]
            slope[i, axis] = (e_up - e_down) / (2 * h)
    np.testing.assert_allclose(f, -slope, atol=1e-5)


def test_straight_chain_at_rest_has_no_force():
    config, chains, _, _ = small_cell(beads=4, closed=())
    config["nucleus"]["radius_nm"] = 5000
    x = np.zeros((8, 3))
    x[:4, 0] = x[4:, 0] = np.arange(4) * 100.0
    x[4:, 1] = 300.0  # homolog B far from A
    _, f, tension = forces(x, config, chains, np.zeros(4, bool),
                           np.zeros(0, np.int64))
    np.testing.assert_allclose(f, 0, atol=1e-12)
    np.testing.assert_allclose(tension, 0, atol=1e-12)


def test_tension_of_a_stretched_chain():
    config, chains, _, _ = small_cell(beads=4, closed=())
    config["nucleus"]["radius_nm"] = 5000
    x = np.zeros((8, 3))
    x[:4, 0] = np.arange(4) * 110.0   # A stretched by 10 nm per bond
    x[4:, 0] = np.arange(4) * 90.0    # B squeezed by 10 nm per bond
    x[4:, 1] = 300.0
    _, f, tension = forces(x, config, chains, np.zeros(4, bool),
                           np.zeros(0, np.int64))
    k = config["axis"]["spring_pN_nm"]
    np.testing.assert_allclose(tension[:3], k * 10)
    np.testing.assert_allclose(tension[3:], -k * 10)
    # Inner forces only: they add up to zero
    np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-12)


def test_wall_and_tether_pull_inward():
    config, chains, sc_closed, tethered = small_cell()
    inside = config["nucleus"]["radius_nm"] - config["chromosomes"]["bead_nm"] / 2
    x = np.zeros((12, 3))
    x[:, 0] = np.linspace(-200, 200, 12)
    x[0] = [0, 0, inside + 50]          # tethered telomere, too far out
    x[11] = [0, 0, -(inside + 50)]      # free telomere of B, out too
    _, f, _ = forces(x, config, chains, np.zeros(6, bool), tethered)
    assert f[0, 2] < 0 and f[11, 2] > 0


def test_neighbour_list_gives_the_same_push_as_all_pairs():
    # Beads walk at random; the list is kept between steps, as in the engine
    rng = np.random.default_rng(4)
    n, diameter, skin, k = 80, 100.0, 100.0, 0.1
    x = rng.uniform(-400, 400, size=(n, 3))
    every_pair = make_neighbours(n)
    i, j = np.triu_indices(n, 1)
    every_pair.pairs[:] = np.stack([i, j], 1)
    every_pair.count[0] = len(i)
    neighbours = make_neighbours(n)
    remade = 0
    for _ in range(300):
        x += rng.normal(scale=8.0, size=x.shape)
        before = neighbours.count[0], neighbours.x_ref[0, 0]
        update_neighbours(x, neighbours, diameter, skin)
        remade += (neighbours.count[0], neighbours.x_ref[0, 0]) != before
        f_list, f_all = np.zeros_like(x), np.zeros_like(x)
        e_list = add_repulsion(x, neighbours, k, diameter, f_list)
        e_all = add_repulsion(x, every_pair, k, diameter, f_all)
        assert e_list == pytest.approx(e_all)
        np.testing.assert_allclose(f_list, f_all, atol=1e-12)
    assert neighbours.count[0] < len(i) / 3   # far fewer pairs to check
    assert 10 < remade < 300                  # remade now and then only
