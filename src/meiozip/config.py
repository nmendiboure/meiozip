"""Read the YAML config: every value not given takes its default.

Units: nm, s, pN. Energy in pN nm (kT = 4.1 pN nm at 300 K).
The seed is not here: it is given to `meiozip run`, one seed = one cell.
"""

import copy

import yaml

DEFAULTS = {
    "physics": {
        "kT_pN_nm": 4.1,                 # thermal energy at 300 K
        # D of a free bead: locus MSD (Herbert et al., 2017, EMBO J)
        "bead_diffusion_nm2_s": 2.5e4,
        "dt_s": 4.0e-4,                  # time step: bonds spread ~10 % too much
    },
    "nucleus": {
        "radius_nm": 1000,
        "wall_spring_pN_nm": 0.1,        # pushes back a bead that goes out
    },
    "chromosomes": {
        "beads": [20],                   # beads per homolog, one per pair
        "bead_nm": 100,                  # size of a bead = rest length of a bond
        "circular": False,               # rings: no telomeres
    },
    "start": {
        "shape": "bouquet",              # straight | circular | bouquet
    },
    "axis": {
        "spring_pN_nm": 0.04,            # bond between 2 neighbour beads
        "bending_kT": 2.0,               # cost of a bend
        "repulsion_pN_nm": 0.1,          # two beads closer than bead_nm
    },
    "telomeres": {
        "attached": "both",              # both | one | none
        "spring_pN_nm": 0.1,             # ties a telomere to the envelope
        # D of an attached telomere = mobility x D (its envelope anchor
        # drags it): csm4 telomere motion (Lee et al., 2012, PLoS Genet)
        "mobility": 0.035,
        "rtm": {                         # rapid telomere movements
            "rate_per_s": 0.5,           # kicks per telomere per second
            # Wild-type telomere motion (Lee et al., 2012, PLoS Genet)
            "force_pN": 2.5,
            "duration_s": 1.0,
        },
    },
    "dsb": {
        "per_pair": 1,                   # drawn at random with the seed
        "beads": [],                     # or chosen: [[pair, bead], ...]
    },
    "sc": {
        "link_nm": 100,                  # rest length of a closed pair
        "spring_pN_nm": 0.04,
        "d1_nm": 200,                    # pioneer link: DSB pair closer than this
        # ~20 % of loci paired after 2 h (Lee et al., 2012, PLoS Genet)
        "kon1_per_s": 0.1,
        "d2_nm": 150,                    # zippering: next to a closed pair
        # SC growth ~67 nm/min (Pollard et al., 2023, Front Cell Dev Biol)
        "kon2_per_s": 0.05,
        "gap_bonus": 1.0,                # kon2 x this if both neighbours closed
        "koff_end_per_s": 0.01,          # last pair of a closed stretch
        "koff_inner_per_s": 0.0,         # pair inside a closed stretch
        "bell_x_nm": 1.0,                # koff(T) = koff0 exp(T x / kT)
        "mature_s": None,                # pioneer link permanent after this; None = never
    },
    "interference": {
        "enabled": False,
        "bell_x_nm": 1.0,                # kon1(T) = kon1 exp(-T x / kT); x < 0: tension helps
    },
    "run": {
        "warmup_s": 10.0,                # no SC, nothing saved
        "duration_s": 100.0,
        "frames": 1000,                  # saved: one every 0.1 s
    },
    "output": {
        "gsd": True,                     # also write a GSD for OVITO
        "mesh": False,                   # also write the sphere of the nucleus
    },
}

CHOICES = {
    ("start", "shape"): ("straight", "circular", "bouquet"),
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

    for pair, bead in config["dsb"]["beads"]:
        if not 0 <= pair < len(chromosomes["beads"]):
            raise ValueError(f"dsb.beads: no pair {pair}")
        if not 0 <= bead < chromosomes["beads"][pair]:
            raise ValueError(f"dsb.beads: pair {pair} has no bead {bead}")

    sc = config["sc"]
    if sc["d2_nm"] > sc["d1_nm"]:
        raise ValueError("sc.d2_nm must not be larger than sc.d1_nm")
    for name in ("kon1_per_s", "kon2_per_s", "koff_end_per_s",
                 "koff_inner_per_s"):
        if sc[name] < 0:
            raise ValueError(f"sc.{name} must be >= 0")

    if not 0 < config["telomeres"]["mobility"] <= 1:
        raise ValueError("telomeres.mobility must be > 0 and <= 1")

    for name in ("kT_pN_nm", "bead_diffusion_nm2_s", "dt_s"):
        if config["physics"][name] <= 0:
            raise ValueError(f"physics.{name} must be > 0")


def read_config(path):
    """The config of a YAML file, with the defaults for what is missing."""
    given = yaml.safe_load(path.read_text()) or {}
    config = merge(DEFAULTS, given)
    check(config)
    return config
