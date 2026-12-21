"""Start positions: bonds one bead long, inside the nucleus, no overlap."""

import copy

import numpy as np
import pytest

from meiozip.chains import TELOMERE, make_chains
from meiozip.config import DEFAULTS
from meiozip.start import BOUQUET_ANGLE, MIN_GAP, make_start


def config_with(shape, beads=(22, 30), circular=False):
    config = copy.deepcopy(DEFAULTS)
    config["start"]["shape"] = shape
    config["chromosomes"]["n_beads"] = list(beads)
    config["chromosomes"]["circular"] = circular
    if circular:
        config["telomeres"]["attached"] = "none"
    return config


def start(config, seed=1):
    chains = make_chains(config, np.random.default_rng(seed))
    xyz = make_start(config, np.random.default_rng(seed))
    return chains, xyz


@pytest.mark.parametrize("shape, circular", [
    ("walk", False), ("bouquet", False), ("circular", False),
    ("circular", True),
])
@pytest.mark.parametrize("seed", range(1, 6))
def test_shapes(shape, circular, seed):
    config = config_with(shape, circular=circular)
    chains, xyz = start(config, seed)
    bead_nm = config["units"]["b"]
    assert xyz.shape == (len(chains.chain), 3)

    a, b = chains.bonds.T
    np.testing.assert_allclose(np.linalg.norm(xyz[a] - xyz[b], axis=1),
                               bead_nm, rtol=1e-9)
    room = config["nucleus"]["R"] - bead_nm / 2
    assert np.linalg.norm(xyz, axis=1).max() <= room * (1 + 1e-12)

    # No two beads overlap, bonded ones aside, in a chromosome or not
    gaps = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    bonded = np.eye(len(xyz), dtype=bool)
    bonded[a, b] = bonded[b, a] = True
    assert gaps[~bonded].min() >= MIN_GAP * bead_nm * (1 - 1e-9)


def telomeres(config, seed=1):
    chains, xyz = start(config, seed)
    ends = xyz[chains.bead_type == TELOMERE]
    return chains, ends


@pytest.mark.parametrize("shape", ["walk", "bouquet"])
def test_telomeres_on_the_engine_sphere(shape):
    config = config_with(shape)
    _, ends = telomeres(config)
    np.testing.assert_allclose(np.linalg.norm(ends, axis=1),
                               config["nucleus"]["R"]
                               - config["units"]["b"] / 2)


def test_walk_telomeres_as_far_apart_as_a_random_chain():
    # sqrt(n - 1) bonds apart: neither stretched nor folded up
    config = config_with("walk")
    _, ends = telomeres(config)
    apart = np.linalg.norm(ends[1::2] - ends[::2], axis=1)
    beads = np.repeat(config["chromosomes"]["n_beads"], 2)
    np.testing.assert_allclose(apart,
                               np.sqrt(beads - 1) * config["units"]["b"])


def test_bouquet_telomeres_in_the_cap():
    config = config_with("bouquet")
    _, ends = telomeres(config)
    tilt = np.arccos(ends[:, 2] / np.linalg.norm(ends, axis=1))
    assert tilt.max() <= BOUQUET_ANGLE + 1e-9


def test_same_seed_same_start():
    config = config_with("walk")
    assert np.array_equal(start(config)[1], start(config)[1])
    assert not np.array_equal(start(config)[1], start(config, seed=2)[1])


def test_no_room():
    config = config_with("walk", beads=(30, 30, 30))
    config["nucleus"]["R"] = 300
    with pytest.raises(RuntimeError, match="no room"):
        start(config)
