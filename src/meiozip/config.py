"""Read the YAML config: every value not given takes its default.

The names are short; the README has a table of what each one means,
its unit and where its value comes from. The polymer (axis, physics.dt)
is in reduced units, the rest in nm, s and pN: see units.py.
The seed is not here: it is given to `meiozip run`, one seed = one cell.
"""

import copy
from math import sqrt

import yaml

DEFAULTS = {
    "units": {
        "b": 100,          # nm, one bead = sigma
        "kT": 4.1,         # pN nm
        "D": 2.5e4,        # nm^2/s, of a free bead; tau = b^2 / D
    },
    "physics": {
        "dt": 1.25e-4,     # tau
        "integrator": "leimkuhler_matthews",
    },
    "nucleus": {
        "R": 1000,         # nm
    },
    "chromosomes": {
        "beads": [20],     # beads per homolog, one number per pair
        "circular": False,
    },
    "start": {
        "shape": "bouquet",
    },
    "axis": {
        "k": 30.0,         # kT / sigma^2, FENE
        "R0": 1.3,         # sigma, FENE
        "kappa": 2.0,      # kT
    },
    "telomeres": {
        "attached": "both",
        "mobility": 0.035,
        "rtm": {
            "rate": 0.5,   # 1/s
            "F": 2.5,      # pN
            "tau": 1.0,    # s
        },
    },
    "dsb": {
        "per_pair": 1,
        "beads": [],       # [[pair, bead], ...]
    },
    "sc": {
        "l0": 100,         # nm
        "k": 0.04,         # pN/nm
        "d1": 200,         # nm
        "kon1": 0.1,       # 1/s
        "d2": 150,         # nm
        "kon2": 0.05,      # 1/s
        "bonus": 1.0,
        "koff_end": 0.01,  # 1/s
        "koff_in": 0.0,    # 1/s
        "x": 1.0,          # nm
        "t_mature": None,  # s; None = never
    },
    "topo": {
        "rate": 0.0,       # 1/s, per contact; 0 = no Topo II
    },
    "interference": {
        "enabled": False,
        "x": 1.0,          # nm
    },
    "run": {
        "warmup": 30.0,    # s
        "duration": 100.0, # s
        "frames": 1000,
    },
    "output": {
        "gsd": True,
        "mesh": False,
    },
}

CHOICES = {
    ("physics", "integrator"): ("euler", "leimkuhler_matthews"),
    ("start", "shape"): ("walk", "circular", "bouquet"),
    ("telomeres", "attached"): ("both", "one", "none"),
}


def merge(defaults, given, where=""):
    """Defaults overwritten by the given values. Unknown keys are refused."""
    merged = copy.deepcopy(defaults)
    for key, value in given.items():
        if key not in defaults:
            raise ValueError(f"unknown key in the config: {where}{key}")
        default = defaults[key]
        if isinstance(default, dict):
            if not isinstance(value, dict):
                raise ValueError(f"{where}{key} must be a section")
            merged[key] = merge(default, value, f"{where}{key}.")
        elif isinstance(default, float) and isinstance(value, str):
            merged[key] = float(value)  # YAML reads 1e5 as text, not 1.0e5
        else:
            merged[key] = value
    return merged


def check(config):
    for (section, key), allowed in CHOICES.items():
        if config[section][key] not in allowed:
            raise ValueError(f"{section}.{key} must be one of {allowed}")

    chromosomes = config["chromosomes"]
    if not 1 <= len(chromosomes["beads"]) <= 3:
        raise ValueError("chromosomes.beads: 1 to 3 pairs")
    if min(chromosomes["beads"]) < 3:
        raise ValueError("chromosomes.beads: at least 3 beads per homolog")
    if chromosomes["circular"] and config["telomeres"]["attached"] != "none":
        raise ValueError("circular chromosomes have no telomeres: "
                         "set telomeres.attached to none")
    if chromosomes["circular"] and config["start"]["shape"] != "circular":
        raise ValueError("circular chromosomes start as rings: "
                         "set start.shape to circular")
    # Attached telomeres are held on the envelope from the first step:
    # walk and bouquet start them there, a ring has none
    if (config["telomeres"]["attached"] != "none"
            and config["start"]["shape"] == "circular"):
        raise ValueError("attached telomeres start on the envelope: set "
                         "start.shape to walk or bouquet, or "
                         "telomeres.attached to none")

    for pair, bead in config["dsb"]["beads"]:
        if not 0 <= pair < len(chromosomes["beads"]):
            raise ValueError(f"dsb.beads: no pair {pair}")
        if not 0 <= bead < chromosomes["beads"][pair]:
            raise ValueError(f"dsb.beads: pair {pair} has no bead {bead}")

    sc = config["sc"]
    if sc["d2"] > sc["d1"]:
        raise ValueError("sc.d2 must not be larger than sc.d1")
    for name in ("kon1", "kon2", "koff_end", "koff_in"):
        if sc[name] < 0:
            raise ValueError(f"sc.{name} must be >= 0")

    if config["topo"]["rate"] < 0:
        raise ValueError("topo.rate must be >= 0")

    if not 0 < config["telomeres"]["mobility"] <= 1:
        raise ValueError("telomeres.mobility must be > 0 and <= 1")

    for name in ("b", "kT", "D"):
        if config["units"][name] <= 0:
            raise ValueError(f"units.{name} must be > 0")
    if config["physics"]["dt"] <= 0:
        raise ValueError("physics.dt must be > 0")

    # Hard beads of size 1 can only let two bonds cross if the bonds
    # reach sqrt(2): R0 must stay below. Above 1, the bond can rest.
    if not 1 < config["axis"]["R0"] < sqrt(2):
        raise ValueError("axis.R0 must be > 1 and < sqrt(2) = 1.41, "
                         "or chains could cross")


def read_config(path):
    """The config of a YAML file, with the defaults for what is missing."""
    given = yaml.safe_load(path.read_text()) or {}
    config = merge(DEFAULTS, given)
    check(config)
    return config
