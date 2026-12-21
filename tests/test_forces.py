"""The forces are minus the slope of the energy. Units: sigma, kT."""

import numpy as np
import pytest

from meiozip.forces import (
    CUTOFF, ForceParams, add_bonds, add_excluded_volume, add_wall,
    compute_forces, fene, make_neighbours, update_neighbours, wca,
)

PARAMS = ForceParams(fene_k=30.0, fene_lmax=1.3, bending=2.0, wall_radius=3.0,
                     sc_k=100.0, sc_l0=1.0)


def two_chains(n=6):
    """Two chains of n beads: bonds, angles and SC pairs, as in chains.py."""
    bonds, angles = [], []
    for start in (0, n):
        bonds += [[start + b, start + b + 1] for b in range(n - 1)]
        angles += [[start + b - 1, start + b, start + b + 1]
                   for b in range(1, n - 1)]
    sc_pairs = [[b, n + b] for b in range(n)]
    return (np.array(bonds, np.int64), np.array(angles, np.int64),
            np.array(sc_pairs, np.int64))


def forces(x, closed=(1, 3), params=PARAMS):
    bonds, angles, sc_pairs = two_chains(len(x) // 2)
    sc_closed = np.zeros(len(sc_pairs), bool)
    sc_closed[list(closed)] = True
    f = np.zeros_like(x)
    tension = np.zeros(len(bonds))
    energy = compute_forces(x, bonds, angles, sc_pairs, sc_closed, params,
                            make_neighbours(bonds, len(x)), f, tension)
    return energy, f, tension


def crumpled_chains(rng):
    """Two crumpled chains, beads 0.85 to 1.15 apart."""
    x = np.zeros((12, 3))
    for start in (0, 6):
        x[start] = [0.0, 1.0 if start else 0.0, 1.5]
        for b in range(1, 6):
            step = rng.normal(size=3)
            x[start + b] = (x[start + b - 1] + rng.uniform(0.85, 1.15)
                            * step / np.linalg.norm(step))
    return x


def test_force_is_minus_slope_of_energy():
    rng = np.random.default_rng(2)
    x = crumpled_chains(rng)
    # The envelope 0.95 sigma from the outermost bead: the wall acts on it
    radius = np.linalg.norm(x, axis=1).max() - 0.5 + 0.95
    params = PARAMS._replace(wall_radius=radius)
    energy, f, _ = forces(x, params=params)
    assert energy > 0
    h = 1e-6  # sigma
    slope = np.zeros_like(x)
    for i in range(len(x)):
        for axis in range(3):
            up, down = x.copy(), x.copy()
            up[i, axis] += h
            down[i, axis] -= h
            slope[i, axis] = (forces(up, params=params)[0]
                               - forces(down, params=params)[0]) / (2 * h)
    np.testing.assert_allclose(f, -slope, rtol=1e-5, atol=1e-5)


def test_wca_is_one_kT_at_contact_and_zero_past_the_cutoff():
    assert wca(1.0)[0] == pytest.approx(1.0)
    assert wca(1.0)[1] == pytest.approx(24.0)
    assert wca(CUTOFF) == (0.0, 0.0)
    assert wca(CUTOFF - 1e-9)[0] == pytest.approx(0.0, abs=1e-6)


def test_bond_at_rest_near_095_and_never_past_r0():
    # Net tension changes sign at the rest length: about 0.95 sigma
    bonds = np.array([[0, 1]], np.int64)
    tension = np.zeros(1)
    lengths = np.linspace(0.9, 1.0, 1001)
    net = []
    for d in lengths:
        x = np.array([[0.0, 0, 0], [d, 0, 0]])
        add_bonds(x, bonds, PARAMS.fene_k, PARAMS.fene_lmax, np.zeros((2, 3)),
                  tension)
        net.append(tension[0])
    rest = lengths[np.argmin(np.abs(net))]
    assert 0.94 < rest < 0.96
    with pytest.raises(ValueError):
        fene(1.3, PARAMS.fene_k, PARAMS.fene_lmax)


def test_straight_chain_at_rest_has_no_force():
    # Bonds at the rest length, chains 3 sigma apart, far from the wall
    bonds = np.array([[0, 1]], np.int64)
    tension = np.zeros(1)
    rest = 0.0
    for d in np.linspace(0.9, 1.0, 100_001):
        x = np.array([[0.0, 0, 0], [d, 0, 0]])
        add_bonds(x, bonds, 30.0, 1.3, np.zeros((2, 3)), tension)
        if tension[0] > 0:
            rest = d
            break
    x = np.zeros((8, 3))
    x[:4, 0] = x[4:, 0] = (np.arange(4) - 1.5) * rest
    x[4:, 1] = 3.0
    params = PARAMS._replace(wall_radius=20.0)
    _, f, tension = forces(x, closed=(), params=params)
    np.testing.assert_allclose(f, 0, atol=1e-3)
    np.testing.assert_allclose(tension, 0, atol=1e-3)


def test_inner_forces_add_up_to_zero():
    x = crumpled_chains(np.random.default_rng(3))
    _, f, _ = forces(x, params=PARAMS._replace(wall_radius=20.0))
    # Zero up to rounding errors of the largest forces
    assert np.abs(f.sum(axis=0)).max() < 1e-12 * np.abs(f).sum()


def test_wall_pushes_inward_only_near_the_envelope():
    radius = PARAMS.wall_radius
    x = np.array([[0.0, 0, radius - 0.45], [0.0, 0, -(radius - 0.5)],
                  [0.0, 0, 0]])
    f = np.zeros_like(x)
    add_wall(x, radius, f)
    assert f[0, 2] < 0 and f[1, 2] > 0
    assert f[1, 2] == pytest.approx(24.0)   # touching: WCA at d = 1
    np.testing.assert_array_equal(f[2], 0)
    with pytest.raises(ValueError):
        add_wall(np.array([[0.0, 0, radius + 0.6]]), radius, f[:1])


def test_neighbour_list_gives_the_same_push_as_all_pairs():
    # Beads walk at random; the list is kept between steps, as in the engine
    rng = np.random.default_rng(4)
    n = 80
    bonds = np.array([[i, i + 1] for i in range(0, n - 1, 2)], np.int64)
    x = rng.uniform(-4, 4, size=(n, 3))
    every_pair = make_neighbours(bonds, n)
    i, j = np.triu_indices(n, 1)
    bonded = np.isin(i, bonds[:, 0]) & (j == i + 1)
    every_pair.pairs[:(~bonded).sum()] = np.stack([i, j], 1)[~bonded]
    every_pair.count[0] = (~bonded).sum()
    neighbours = make_neighbours(bonds, n)
    remade = 0
    for _ in range(300):
        x += rng.normal(scale=0.05, size=x.shape)
        before = neighbours.x_ref[0, 0]
        update_neighbours(x, neighbours)
        remade += neighbours.x_ref[0, 0] != before
        f_list, f_all = np.zeros_like(x), np.zeros_like(x)
        e_list = add_excluded_volume(x, neighbours, f_list)
        e_all = add_excluded_volume(x, every_pair, f_all)
        assert e_list == pytest.approx(e_all)
        np.testing.assert_allclose(f_list, f_all, atol=1e-9)
    listed = {tuple(p) for p in neighbours.pairs[:neighbours.count[0]]}
    assert not listed & {tuple(b) for b in bonds}   # no bonded pair
    assert neighbours.count[0] < len(i) / 3         # far fewer pairs
    assert 5 < remade < 300                         # remade now and then
