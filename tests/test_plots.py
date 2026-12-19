"""The figures of a folder of cells."""

import h5py
import numpy as np
import pytest

from meiozip.cli import main
from meiozip.plots import link_distance_of_bonds, plot_folder

CONFIG = """
chromosomes:
  beads: [6, 8]
sc:
  kon1_per_s: 100.0
  d1_nm: 2000
run:
  warmup_s: 0.01
  duration_s: 0.2
  frames: 20
output:
  gsd: false
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("plots")
    config = tmp / "small.yaml"
    config.write_text(CONFIG)
    out = tmp / "cells"
    main(["batch", "-c", str(config), "-n", "2", "-w", "1", "-o", str(out)])
    return out


def test_six_figures(folder):
    written = plot_folder(folder, formats=("png",))
    assert sorted(p.stem for p in written) == [
        "distance_map", "msd", "pairing", "polymer", "tension_map",
        "tension_profile"]
    assert all(p.stat().st_size > 1000 for p in written)


def test_plot_command(folder, capsys):
    main(["plot", str(folder), "-s", "2"])
    assert "Saved in" in capsys.readouterr().out
    assert (folder / "plots" / "pairing.pdf").exists()


def test_missing_cell_gives_a_short_message(folder):
    with pytest.raises(SystemExit, match="no .*cell_0009.h5"):
        main(["plot", str(folder), "-s", "9"])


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
