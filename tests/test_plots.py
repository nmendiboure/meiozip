"""The figures of a folder of cells."""

import h5py
import numpy as np
import pytest

from meiozip.cli import main
from meiozip.chains import AXIS, TELOMERE
from meiozip.plots import (
    link_distance_of_bonds, mean_ci, measure_first_link, measure_msd,
    plot_folder,
)

CONFIG = """
chromosomes:
  n_beads: [6, 8]
sc:
  kon1: 100.0
  d1: 2000
run:
  t_warmup: 0.01
  t_run: 0.2
  n_frames: 20
output:
  gsd: false
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("plots")
    config = tmp / "small.yaml"
    config.write_text(CONFIG)
    out = tmp / "cells"
    main(["batch", "-c", str(config), "-n", "2", "-w", "1", "-p", "0",
          "-o", str(out)])
    return out


def test_seven_figures(folder):
    written = plot_folder(folder, fmt="png")
    assert sorted(p.stem for p in written) == [
        "distance_map", "first_link", "msd", "pairing", "polymer",
        "tension_map", "tension_profile"]
    assert all(p.stat().st_size > 1000 for p in written)


def test_plot_command(folder, capsys):
    main(["plot", str(folder), "-s", "2"])
    assert "Saved in" in capsys.readouterr().out
    assert (folder / "plots" / "pairing.pdf").exists()


def test_plot_format(folder):
    png = folder / "plots" / "pairing.png"
    png.unlink(missing_ok=True)
    main(["plot", str(folder)])
    assert not png.exists()        # pdf only by default
    main(["plot", str(folder), "--plot-format", "png"])
    assert png.exists()


def test_missing_cell_gives_a_short_message(folder):
    with pytest.raises(SystemExit, match="no .*cell_0009.h5"):
        main(["plot", str(folder), "-s", "9"])


def test_first_link(tmp_path):
    # 2 pairs of 2 beads: SC pairs 0, 1 on pair 0 and 2, 3 on pair 1
    with h5py.File(tmp_path / "cell.h5", "w") as file:
        file.attrs["dt_s"] = 0.5
        file["pair"] = [0, 0, 0, 0, 1, 1, 1, 1]
        file["sc_pairs"] = [[0, 2], [1, 3], [4, 6], [5, 7]]
        file["events"] = [[4, 1, 1], [6, 0, 2], [9, 1, 3], [10, 0, 1]]
        assert measure_first_link(file).tolist() == [2.0, np.inf]
        del file["events"]
        file["events"] = np.zeros((0, 3), int)     # nothing happened
        assert measure_first_link(file).tolist() == [np.inf, np.inf]


def test_mean_ci():
    mean, half = mean_ci([[1, 5, np.nan], [2, np.nan, np.nan],
                          [3, np.nan, np.nan]])
    np.testing.assert_allclose(mean, [2, 5, np.nan])
    # 3 cells, s = 1: t = 4.303 for 2 degrees of freedom
    np.testing.assert_allclose(half, [4.303 / np.sqrt(3), np.nan, np.nan],
                               rtol=1e-3)


def test_link_distance(folder):
    # The bond next to a closed pair is half a bead away from it
    with h5py.File(folder / "cell_0001.h5") as file:
        closed = file["sc_closed"][:]
        distance = link_distance_of_bonds(file)
        frame = int(np.argmax(closed.any(axis=1)))
        assert closed[frame].any(), "no SC link formed in the test cell"
        pair_of = file["pair"][:][file["sc_pairs"][:, 0]]
        bond_pair = file["pair"][:][file["bonds"][:, 0]]
        for p in np.unique(pair_of):
            has_link = closed[frame][pair_of == p].any()
            on_p = distance[frame][bond_pair == p]
            if has_link:
                assert on_p.min() == 0.5
            else:
                assert np.isinf(on_p).all()


def test_msd_of_telomeres_is_of_the_attached_beads():
    # 4 beads, 0 and 3 attached; only they move, by 10 nm per frame
    x = np.zeros((5, 4, 3))
    x[:, [0, 3], 0] = 10.0 * np.arange(5)[:, None]
    file = {"positions": x, "tethered": np.array([0, 3]),
            "bead_type": np.array([TELOMERE, AXIS, AXIS, TELOMERE])}
    msd = measure_msd(file, [1, 2])
    np.testing.assert_allclose(msd["telomeres"], [100.0, 400.0])
    np.testing.assert_allclose(msd["inner"], [0.0, 0.0])
