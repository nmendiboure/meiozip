"""The crossing detector sees bonds pass through each other, and the
engine never lets them. Units: sigma.

The 1 h check of a yeast cell is long (~30 min): it runs only with
MEIOZIP_LONG=1 in the environment.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from meiozip.chains import make_chains
from meiozip.config import read_config
from meiozip.crossings import count_crossings
from meiozip.engine import Engine
from meiozip.start import make_start
from meiozip.telomeres import attached_telomeres
from meiozip.units import make_units

BONDS = np.array([[0, 1], [2, 3]], np.int64)
YEAST = Path(__file__).parents[1] / "configs" / "yeast.yaml"


def two_bonds(height):
    """Bond 0-1 along x at z = 0; bond 2-3 along y at z = height."""
    x = np.zeros((4, 3))
    x[0], x[1] = [-0.5, 0, 0], [0.5, 0, 0]
    x[2], x[3] = [0, -0.5, height], [0, 0.5, height]
    return x


def crossings(x0, x1):
    return count_crossings(x0, x1, BONDS, np.zeros((10, 2), np.int64))


def test_a_bond_through_another_is_seen():
    assert crossings(two_bonds(0.1), two_bonds(-0.1)) == 1
    assert crossings(two_bonds(-0.1), two_bonds(0.1)) == 1


def test_no_crossing_when_bonds_pass_beside():
    x0, x1 = two_bonds(0.1), two_bonds(-0.1)
    x0[2:, 0] += 0.8   # bond 2-3 moved past the end of bond 0-1
    x1[2:, 0] += 0.8
    assert crossings(x0, x1) == 0
    assert crossings(two_bonds(0.3), two_bonds(0.1)) == 0   # no pass


def test_one_step_or_many_small_ones_see_the_same():
    # Free beads walking at random: bonds cross now and then
    rng = np.random.default_rng(1)
    n = 40
    bonds = np.array([[i, i + 1] for i in range(n - 1)], np.int64)
    found = np.zeros((100, 2), np.int64)
    x = rng.uniform(-1.5, 1.5, size=(n, 3))
    whole, split = 0, 0
    for _ in range(2000):
        x_next = x + rng.normal(scale=0.03, size=x.shape)
        whole += count_crossings(x, x_next, bonds, found)
        for k in range(10):
            a = x + k / 10 * (x_next - x)
            b = x + (k + 1) / 10 * (x_next - x)
            split += count_crossings(a, b, bonds, found)
        x = x_next
    assert whole > 20
    assert whole == split


def yeast_engine(seed=1):
    config = read_config(YEAST)
    rng = np.random.default_rng(seed)
    chains = make_chains(config, rng)
    x = make_start(config, rng)
    tethered = attached_telomeres(chains, config["telomeres"]["attached"],
                                  rng)
    engine = Engine(config, chains, x, tethered, seed, check_crossings=True)
    return config, engine


def test_no_crossing_in_a_yeast_cell():
    config, engine = yeast_engine()
    dt_s = make_units(config).seconds(config["physics"]["dt"])
    engine.advance(round(5.0 / dt_s))   # 5 s, with RTM kicks and the SC
    assert engine.state.crossings[0] == 0


@pytest.mark.skipif(os.environ.get("MEIOZIP_LONG") != "1",
                    reason="~30 min: set MEIOZIP_LONG=1")
def test_no_crossing_in_one_hour():
    config, engine = yeast_engine()
    dt_s = make_units(config).seconds(config["physics"]["dt"])
    engine.advance(round(3600.0 / dt_s))
    assert engine.state.crossings[0] == 0
