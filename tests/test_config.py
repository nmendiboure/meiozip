"""The YAML is read with the defaults, and wrong values are refused."""

import pytest

from meiozip.config import DEFAULTS, read_config


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_empty_file_gives_defaults(tmp_path):
    assert read_config(write(tmp_path, "")) == DEFAULTS


def test_given_values_replace_defaults(tmp_path):
    config = read_config(write(tmp_path, """
chromosomes:
  n_beads: [30, 40]
telomeres:
  rtm:
    F: 0.05
units:
  D: 2e5
"""))
    assert config["chromosomes"]["n_beads"] == [30, 40]
    assert config["units"]["b"] == 100           # still the default
    assert config["telomeres"]["rtm"]["F"] == 0.05
    assert config["telomeres"]["rtm"]["kon"] == 0.5
    assert config["units"]["D"] == 2e5


@pytest.mark.parametrize("text, message", [
    ("sc:\n  kon3: 1", "unknown key in the config: sc.kon3"),
    ("start:\n  shape: spiral", "start.shape must be one of"),
    ("chromosomes:\n  n_beads: [20, 20, 20, 20]", "1 to 3 pairs"),
    ("chromosomes:\n  circular: true", "circular chromosomes have no telomeres"),
    ("dsb:\n  beads: [[0, 20]]", "pair 0 has no bead 20"),
    ("sc:\n  d2: 300", "d2 must not be larger"),
    ("physics:\n  dt: 0", "dt must be > 0"),
    ("units:\n  b: -1", "units.b must be > 0"),
    ("axis:\n  lmax: 1.5", "chains could cross"),
    ("start:\n  shape: circular", "attached telomeres start on the"),
    ("telomeres:\n  mobility: 0", "mobility must be > 0 and <= 1"),
])
def test_wrong_values(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_config(write(tmp_path, text))


def test_rings_start_as_rings(tmp_path):
    text = ("chromosomes:\n  circular: true\n"
            "telomeres:\n  attached: none\n")
    with pytest.raises(ValueError, match="start as rings"):
        read_config(write(tmp_path, text))
