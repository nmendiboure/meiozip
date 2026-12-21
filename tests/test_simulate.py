"""Cells simulated alone or in parallel are the same, and kept."""

import copy

import h5py
import numpy as np
import pytest

from meiozip.config import DEFAULTS
from meiozip.files import cell_path
from meiozip.simulate import simulate, simulate_many


@pytest.fixture
def config():
    config = copy.deepcopy(DEFAULTS)
    config["run"] = {"t_warmup": 0.01, "t_run": 0.02, "n_frames": 2}
    config["sc"].update(kon1=1e3, kon2=1e3, d1=500, d2=500)
    return config


def read(path):
    with h5py.File(path) as file:
        return file["positions"][:], file["events"][:], file["time_s"][:]


def test_one_cell(config, tmp_path):
    path = tmp_path / "cell.h5"
    simulate(config, 1, path, verbose=False)
    positions, events, time_s = read(path)
    assert positions.shape == (2, 40, 3)
    np.testing.assert_allclose(time_s, [0.01, 0.02])
    assert len(events) > 0
    # Event steps start at 0 when the SC is switched on
    # 0.02 s = 400 steps of 5e-5 s
    assert 0 <= events[:, 0].min() and events[:, 0].max() < 400
    assert path.with_suffix(".gsd").exists()
    assert not path.with_suffix(".part").exists()


def test_parallel_gives_the_same_cells(config, tmp_path):
    assert simulate_many(config, 3, tmp_path, workers=2) == []
    for seed in (1, 2, 3):
        alone = tmp_path / "alone.h5"
        simulate(config, seed, alone, verbose=False)
        for a, b in zip(read(alone), read(cell_path(tmp_path, seed))):
            assert np.array_equal(a, b)


def test_finished_cells_are_kept(config, tmp_path):
    simulate_many(config, 1, tmp_path, workers=1)
    first = cell_path(tmp_path, 1)
    date = first.stat().st_mtime_ns
    simulate_many(config, 2, tmp_path, workers=1)
    assert first.stat().st_mtime_ns == date
    assert cell_path(tmp_path, 2).exists()


def test_settings_are_never_mixed(config, tmp_path):
    simulate_many(config, 1, tmp_path, workers=1)
    config["sc"]["kon1"] = 5.0
    with pytest.raises(ValueError, match="other settings"):
        simulate_many(config, 1, tmp_path, workers=1)


def test_failed_cells_are_returned(config, tmp_path):
    config["physics"]["dt"] = 1e-2   # tau: refused by the engine
    assert simulate_many(config, 2, tmp_path, workers=1) == [1, 2]


def test_warmup_is_saved_and_shown_first(config, tmp_path):
    import gsd.hoomd
    config["run"]["t_warmup"] = 0.03   # 3 frames of 0.01 s
    path = tmp_path / "cell.h5"
    simulate(config, 1, path, verbose=False)
    with h5py.File(path) as file:
        np.testing.assert_allclose(file["warmup/time_s"][:],
                                   [-0.02, -0.01, 0.0])
        warmup = file["warmup/positions"][:]
        # Bouquet: the attached telomeres are held still
        tethered = file["tethered"][:]
        np.testing.assert_allclose(warmup[0, tethered], warmup[-1, tethered],
                                   atol=1e-3)
        assert not np.allclose(warmup[0], warmup[-1])
    with gsd.hoomd.open(path.with_suffix(".gsd")) as frames:
        assert len(frames) == 3 + 2
