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
  beads: [30, 40]
telomeres:
  rtm:
    force_pN: 0.05
physics:
  bead_diffusion_nm2_s: 2e5
"""))
    assert config["chromosomes"]["beads"] == [30, 40]
    assert config["chromosomes"]["bead_nm"] == 100     # still the default
    assert config["telomeres"]["rtm"]["force_pN"] == 0.05
    assert config["telomeres"]["rtm"]["rate_per_s"] == 0.5
    assert config["physics"]["bead_diffusion_nm2_s"] == 2e5


@pytest.mark.parametrize("text, message", [
    ("sc:\n  kon3_per_s: 1", "unknown key in the config: sc.kon3_per_s"),
    ("start:\n  shape: spiral", "start.shape must be one of"),
    ("chromosomes:\n  beads: [20, 20, 20, 20]", "1 to 3 pairs"),
    ("chromosomes:\n  circular: true", "circular chromosomes have no telomeres"),
    ("dsb:\n  beads: [[0, 20]]", "pair 0 has no bead 20"),
    ("sc:\n  d2_nm: 300", "d2_nm must not be larger"),
    ("physics:\n  dt_s: 0", "dt_s must be > 0"),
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
