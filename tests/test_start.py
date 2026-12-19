"""Start positions: bonds at rest length, inside the nucleus, no overlap."""

import copy

import numpy as np
import pytest

from meiozip.chains import TELOMERE, make_chains
from meiozip.config import DEFAULTS
from meiozip.start import BOUQUET_ANGLE, MIN_GAP, make_start


def config_with(shape, beads=(12, 10, 8), circular=False):
    config = copy.deepcopy(DEFAULTS)
    config["start"]["shape"] = shape
    config["chromosomes"]["beads"] = list(beads)
    config["chromosomes"]["circular"] = circular
    return config


def start(config, seed=1):
    chains = make_chains(config, np.random.default_rng(seed))
    xyz = make_start(config, np.random.default_rng(seed))
    return chains, xyz


@pytest.mark.parametrize("shape, circular", [
    ("straight", False), ("circular", False), ("circular", True),
    ("bouquet", False),
])
def test_shapes(shape, circular):
    config = config_with(shape, circular=circular)
    chains, xyz = start(config)
    bead_nm = config["chromosomes"]["bead_nm"]
    radius = config["nucleus"]["radius_nm"]
    assert xyz.shape == (len(chains.chain), 3)

    a, b = chains.bonds.T
    np.testing.assert_allclose(np.linalg.norm(xyz[a] - xyz[b], axis=1),
                               bead_nm)
    assert np.linalg.norm(xyz, axis=1).max() <= radius - bead_nm / 2

    gaps = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    other_chain = chains.chain[:, None] != chains.chain[None]
    assert gaps[other_chain].min() >= MIN_GAP * bead_nm


def test_bouquet_telomeres_on_top():
    config = config_with("bouquet")
    chains, xyz = start(config)
    telomeres = xyz[chains.bead_type == TELOMERE]
    distance = np.linalg.norm(telomeres, axis=1)
    radius = config["nucleus"]["radius_nm"]
    # The second arm is one bead aside and may be one bead shorter
    assert distance.min() > radius - 200
    angle = np.arccos(telomeres[:, 2] / distance)
    assert angle.max() < BOUQUET_ANGLE + 0.2


def test_same_seed_same_start():
    config = config_with("straight")
    assert np.array_equal(start(config)[1], start(config)[1])
    assert not np.array_equal(start(config)[1], start(config, seed=2)[1])


def test_too_long():
    with pytest.raises(ValueError, match="too long"):
        start(config_with("straight", beads=(30,)))
