"""Beads, bonds, partners and DSBs of the chromosomes."""

import copy

import numpy as np
import pytest

from meiozip.chains import AXIS, DSB, TELOMERE, make_chains
from meiozip.config import DEFAULTS


def config_with(beads=(20,), circular=False, per_pair=1, dsb_beads=()):
    config = copy.deepcopy(DEFAULTS)
    config["chromosomes"]["beads"] = list(beads)
    config["chromosomes"]["circular"] = circular
    config["dsb"]["per_pair"] = per_pair
    config["dsb"]["beads"] = [list(d) for d in dsb_beads]
    return config


def make(seed=1, **kwargs):
    return make_chains(config_with(**kwargs), np.random.default_rng(seed))


def test_linear_pairs():
    chains = make(beads=(10, 5))
    assert len(chains.chain) == 2 * (10 + 5)
    assert chains.chain.tolist() == [0] * 10 + [1] * 10 + [2] * 5 + [3] * 5
    assert len(chains.bonds) == 2 * 9 + 2 * 4
    assert len(chains.angles) == 2 * 8 + 2 * 3
    ends = chains.position[chains.bead_type == TELOMERE]
    assert len(ends) == 4 * 2
    assert set(ends.tolist()) == {0, 9, 4}
    # Bonds only inside a chromosome, between neighbours
    a, b = chains.bonds.T
    assert np.all(chains.chain[a] == chains.chain[b])
    assert np.all(chains.position[b] - chains.position[a] == 1)


def test_rings():
    chains = make(beads=(10,), circular=True)
    assert len(chains.bonds) == 2 * 10
    assert len(chains.angles) == 2 * 10
    assert TELOMERE not in chains.bead_type
    assert [9, 0] in chains.bonds.tolist()


def test_partners_face_each_other():
    chains = make(beads=(10, 5))
    bead = np.arange(len(chains.chain))
    assert np.all(chains.partner[chains.partner] == bead)
    assert np.all(chains.position[chains.partner] == chains.position)
    assert np.all(chains.pair[chains.partner] == chains.pair)
    assert np.all(chains.chain[chains.partner] != chains.chain)


def test_dsb():
    chains = make(beads=(20, 20, 20), per_pair=3)
    assert chains.sc_dsb.sum() == 9
    # One broken bead per DSB pair, never a telomere
    broken = np.flatnonzero(chains.bead_type == DSB)
    assert len(broken) == 9
    assert np.all(chains.bead_type[chains.partner[broken]] == AXIS)
    assert np.all(chains.position[broken] > 0)
    assert np.all(chains.position[broken] < 19)


def test_chosen_dsb_and_seed():
    chains = make(beads=(20, 20), per_pair=2, dsb_beads=[(1, 7)])
    pair_1 = chains.sc_pairs[chains.sc_dsb][:, 0]
    assert 20 * 2 + 7 in pair_1.tolist()
    assert chains.sc_dsb.sum() == 4
    same = make(beads=(20, 20), per_pair=2, dsb_beads=[(1, 7)])
    assert np.array_equal(chains.bead_type, same.bead_type)
    other = make(seed=2, beads=(20, 20), per_pair=2, dsb_beads=[(1, 7)])
    assert not np.array_equal(chains.bead_type, other.bead_type)


def test_too_many_dsb():
    with pytest.raises(ValueError, match="not enough beads"):
        make(beads=(5,), per_pair=4)
