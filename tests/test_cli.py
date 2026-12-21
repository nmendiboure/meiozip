"""The `meiozip` command, from a YAML file to the result files."""

import pytest

from meiozip.cli import main, pick_cells
from meiozip.files import cell_path
from meiozip.simulate import simulate

CONFIG = """
run:
  t_warmup: 0.01
  t_run: 0.02
  n_frames: 2
output:
  gsd: false
"""


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "small.yaml"
    path.write_text(CONFIG)
    return path


def test_run(config, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["run", "-c", str(config), "-s", "3"])
    assert (tmp_path / "data" / "small" / "cell_0003.h5").exists()
    assert "Saved in data/small/cell_0003.h5" in capsys.readouterr().out


def test_run_plot_and_gsd(config, tmp_path):
    main(["run", "-c", str(config), "-o", str(tmp_path / "a" / "cell.h5"),
          "-p", "-g"])
    assert (tmp_path / "a" / "cell.gsd").exists()   # though off in the config
    plots = tmp_path / "a" / "plots" / "cell"
    assert [p.suffix for p in plots.iterdir()] == [".pdf"] * 7


def test_run_plot_format_turns_plot_on(config, tmp_path):
    main(["run", "-c", str(config), "-o", str(tmp_path / "a" / "cell.h5"),
          "--plot-format", "png"])
    plots = tmp_path / "a" / "plots" / "cell"
    assert [p.suffix for p in plots.iterdir()] == [".png"] * 7


@pytest.mark.parametrize("in_config, option, made", [
    ("false", ["-m"], True), ("true", ["--no-mesh"], False),
    ("true", [], True), ("false", [], False)])
def test_run_mesh(config, tmp_path, monkeypatch, in_config, option, made):
    config.write_text(CONFIG + f"  mesh: {in_config}\n")
    spheres = []
    monkeypatch.setattr("meiozip.simulate.make_sphere",
                        lambda radius, path: spheres.append(path))
    main(["run", "-c", str(config), "-o", str(tmp_path / "a" / "cell.h5"),
          *option])
    assert spheres == ([tmp_path / "a" / "sphere_r1000nm.obj"] if made else [])


def test_batch(config, tmp_path):
    folder = tmp_path / "out"
    main(["batch", "-c", str(config), "-n", "2", "-w", "1", "-p", "0",
          "-o", str(folder)])
    assert sorted(p.name for p in folder.iterdir()) == [
        "cell_0001.h5", "cell_0002.h5"]


def test_batch_plots(config, tmp_path):
    # 3 cells by default, but there are only 2; -A adds those of all cells
    folder = tmp_path / "out"
    main(["batch", "-c", str(config), "-n", "2", "-w", "1", "-A",
          "-o", str(folder)])
    plots = folder / "plots"
    assert sorted(p.name for p in plots.iterdir() if p.is_dir()) == [
        "cell_0001", "cell_0002"]
    assert len(list(plots.glob("*.pdf"))) == 7


def test_batch_with_a_failed_cell_still_plots_the_others(
        config, tmp_path, monkeypatch):
    def fail_on_2(config, seed, path, verbose):
        if seed == 2:
            raise RuntimeError("no room")
        simulate(config, seed, path, verbose)
    monkeypatch.setattr("meiozip.simulate.simulate", fail_on_2)
    with pytest.raises(SystemExit, match="Failed cells"):
        main(["batch", "-c", str(config), "-n", "2", "-w", "1",
              "-o", str(tmp_path / "out")])
    assert [p.name for p in (tmp_path / "out" / "plots").iterdir()] == [
        "cell_0001"]


def test_pick_cells(tmp_path):
    for seed in range(1, 11):
        cell_path(tmp_path, seed).touch()
    picked = pick_cells(tmp_path, 10, 5)
    assert len(set(picked)) == 5
    assert picked == pick_cells(tmp_path, 10, 5)     # same batch, same cells
    assert len(pick_cells(tmp_path, 10, 20)) == 10   # no more than exist
    assert pick_cells(tmp_path, 10, 0) == []


def test_wrong_config_gives_a_short_message(config, tmp_path):
    config.write_text("sc:\n  kon3_per_s: 1\n")
    with pytest.raises(SystemExit, match="unknown key in the config"):
        main(["run", "-c", str(config), "-o", str(tmp_path / "x.h5")])
