"""The `meiozip` command, from a YAML file to the result files."""

import pytest

from meiozip.cli import main

CONFIG = """
run:
  warmup_s: 0.01
  duration_s: 0.02
  frames: 2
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


def test_batch(config, tmp_path):
    folder = tmp_path / "out"
    main(["batch", "-c", str(config), "-n", "2", "-w", "1", "-o", str(folder)])
    assert sorted(p.name for p in folder.iterdir()) == [
        "cell_0001.h5", "cell_0002.h5"]


def test_wrong_config_gives_a_short_message(config, tmp_path):
    config.write_text("sc:\n  kon3_per_s: 1\n")
    with pytest.raises(SystemExit, match="unknown key in the config"):
        main(["run", "-c", str(config), "-o", str(tmp_path / "x.h5")])
