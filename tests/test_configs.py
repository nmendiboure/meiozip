"""The configs of configs/ are valid, and test.yaml runs."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from meiozip.cli import main
from meiozip.config import DEFAULTS, read_config
from meiozip.start import make_start

CONFIGS = Path(__file__).parents[1] / "configs"


def test_yeast_yaml_is_the_defaults_with_2_pairs_and_topo():
    config = read_config(CONFIGS / "yeast.yaml")
    config["chromosomes"]["n_beads"] = DEFAULTS["chromosomes"]["n_beads"]
    config["topo"]["kon"] = DEFAULTS["topo"]["kon"]
    assert config == DEFAULTS


@pytest.mark.parametrize("seed", range(1, 6))
def test_yeast_chromosomes_fit_in_the_bouquet(seed):
    config = read_config(CONFIGS / "yeast.yaml")
    x = make_start(config, np.random.default_rng(seed))
    assert len(x) == 2 * (22 + 30)


def test_test_yaml_runs(tmp_path):
    output = tmp_path / "cell.h5"
    main(["run", "-c", str(CONFIGS / "test.yaml"), "-o", str(output)])
    with h5py.File(output) as file:
        assert file["positions"].shape == (200, 40, 3)
    assert output.with_suffix(".gsd").exists()
