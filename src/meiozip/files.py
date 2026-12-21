"""Result files: one HDF5 per cell, and a GSD to watch it in OVITO.

The HDF5 is in nm, pN and s; its datasets are listed in the README.
"""

from importlib.metadata import version

import h5py
import numpy as np
import yaml

from meiozip.chains import TYPE_NAMES
from meiozip.units import make_units
from meiozip.zipper import EVENT_NAMES

GSD_DIAMETER = 0.6   # beads drawn smaller than they are, to see the bonds


def cell_path(folder, seed):
    return folder / f"cell_{seed:04d}.h5"


###############################################################################
# Write the HDF5
###############################################################################

def create_h5(path, config, seed, chains, tethered, n_warmup_frames=0):
    """Create the file and write what does not change over time."""
    n_frames = config["run"]["n_frames"]
    n_beads = len(chains.chain)
    n_pairs = len(chains.sc_pairs)
    n_bonds = len(chains.bonds)
    file = h5py.File(path, "w")

    for name in ("chain", "pair", "position", "bead_type", "partner",
                 "bonds", "angles", "sc_pairs", "sc_dsb"):
        file[name] = getattr(chains, name)
    file["tethered"] = tethered

    # One row per frame
    def per_frame(name, shape, dtype):
        file.create_dataset(name, (n_frames, *shape), dtype,
                            chunks=(1, *shape), compression="gzip")

    per_frame("positions", (n_beads, 3), np.float32)
    per_frame("sc_closed", (n_pairs,), bool)
    per_frame("sc_permanent", (n_pairs,), bool)
    per_frame("tension", (n_bonds,), np.float32)
    file.create_dataset("time_s", (n_frames,), float)
    # One row per SC event: (step, SC pair, code)
    file.create_dataset("events", (0, 3), np.int64, maxshape=(None, 3),
                        chunks=(1024, 3))
    # The warmup, apart
    file.create_dataset("warmup/positions", (n_warmup_frames, n_beads, 3),
                        np.float32, compression="gzip",
                        chunks=(1, n_beads, 3) if n_warmup_frames else None)
    file.create_dataset("warmup/time_s", (n_warmup_frames,), float)

    file.attrs.update({
        "version": version("meiozip"),
        "seed": seed,
        "config": yaml.safe_dump(config, sort_keys=False),
        "type_names": TYPE_NAMES,
        "event_names": EVENT_NAMES,
        "bead_nm": config["units"]["b"],
        "radius_nm": config["nucleus"]["R"],
        "dt_s": make_units(config).seconds(config["physics"]["dt"]),
        "circular": chains.circular,
    })
    return file


def write_frame(file, frame, time_s, positions_nm, state, tension):
    """Save frame number `frame`: positions, SC state, mean axis tension."""
    file["time_s"][frame] = time_s
    file["positions"][frame] = positions_nm
    file["sc_closed"][frame] = state.closed
    file["sc_permanent"][frame] = state.permanent
    file["tension"][frame] = tension


def write_warmup(file, frame, time_s, positions_nm):
    """Save frame number `frame` of the warmup (time_s <= 0)."""
    file["warmup/time_s"][frame] = time_s
    file["warmup/positions"][frame] = positions_nm


def append_events(file, events):
    """Add rows (step, SC pair, code) at the end of the events."""
    dataset = file["events"]
    n = len(dataset)
    dataset.resize(n + len(events), axis=0)
    dataset[n:] = events


###############################################################################
# Read the HDF5
###############################################################################

def config_of(file):
    """The config a cell was simulated with, from its open file."""
    return yaml.safe_load(file.attrs["config"])


def saved_config(path):
    """The same, from the path of the file."""
    with h5py.File(path) as file:
        return config_of(file)


###############################################################################
# GSD, for OVITO
###############################################################################

def export_gsd(h5_path, gsd_path):
    """Convert a result to GSD: the warmup, then the run.

    Lengths are in beads, so that the default bond width of OVITO works.
    Charge = pair number + 1, to color the pairs in OVITO.
    """
    import gsd.hoomd

    with h5py.File(h5_path) as file:
        bead_nm = file.attrs["bead_nm"]
        warmup = file["warmup/positions"][:]
        positions = np.concatenate([warmup, file["positions"][:]]) / bead_nm
        # No SC during the warmup
        no_sc = np.zeros((len(warmup), file["sc_closed"].shape[1]), bool)
        closed = np.concatenate([no_sc, file["sc_closed"][:]])
        bonds = file["bonds"][:]
        sc_pairs = file["sc_pairs"][:]
        bead_type = file["bead_type"][:]
        pair = file["pair"][:]
        type_names = list(file.attrs["type_names"])
        box = 2.2 * file.attrs["radius_nm"] / bead_nm

    with gsd.hoomd.open(gsd_path, "w") as out:
        for step, xyz in enumerate(positions):
            # Bonds drawn: the axes, and the SC pairs closed at that time
            links = sc_pairs[closed[step]]
            frame = gsd.hoomd.Frame()
            frame.configuration.step = step
            frame.configuration.box = [box, box, box, 0, 0, 0]
            frame.particles.N = len(xyz)
            frame.particles.position = xyz
            frame.particles.types = type_names
            frame.particles.typeid = bead_type
            frame.particles.diameter = np.full(len(xyz), GSD_DIAMETER,
                                               np.float32)
            frame.particles.charge = (pair + 1).astype(np.float32)
            frame.bonds.N = len(bonds) + len(links)
            frame.bonds.types = ["axis", "sc"]
            frame.bonds.typeid = np.repeat([0, 1], [len(bonds), len(links)])
            frame.bonds.group = np.concatenate([bonds, links])
            out.append(frame)
