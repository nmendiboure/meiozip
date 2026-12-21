"""The HDF5 keeps what the engine did, and the GSD shows it."""

import copy

import gsd.hoomd
import h5py
import numpy as np

from meiozip.chains import make_chains
from meiozip.config import DEFAULTS
from meiozip.engine import Engine
from meiozip.files import (
    append_events,
    cell_path,
    create_h5,
    export_gsd,
    saved_config,
    write_frame,
)
from meiozip.start import make_start
from meiozip.telomeres import attached_telomeres


def test_write_read_and_export(tmp_path):
    config = copy.deepcopy(DEFAULTS)
    config["run"]["n_frames"] = 3
    config["sc"].update(kon1=1e3, kon2=1e3, d1=500, d2=500)
    rng = np.random.default_rng(1)
    chains = make_chains(config, rng)
    x = make_start(config, rng)
    tethered = attached_telomeres(chains, "both", rng)
    engine = Engine(config, chains, x, tethered, seed=1)

    path = cell_path(tmp_path, 7)
    assert path.name == "cell_0007.h5"
    all_events = []
    with create_h5(path, config, 7, chains, tethered) as file:
        for frame in range(3):
            events, tension = engine.advance(100)
            write_frame(file, frame, engine.time_s, engine.positions_nm,
                        engine.state, tension)
            append_events(file, events)
            all_events.append(events)
        last_x = engine.positions_nm.copy()
        last_closed = engine.state.closed.copy()

    assert saved_config(path) == config
    with h5py.File(path) as file:
        np.testing.assert_allclose(file["positions"][2], last_x, rtol=1e-6)
        assert np.array_equal(file["sc_closed"][2], last_closed)
        assert np.array_equal(file["events"][:], np.concatenate(all_events))
        assert len(file["events"]) > 0
        dt_s = config["physics"]["dt"] * 0.4   # tau = 0.4 s
        np.testing.assert_allclose(file["time_s"][:],
                                   np.array([100, 200, 300]) * dt_s)
        assert np.array_equal(file["bonds"][:], chains.bonds)
        assert file.attrs["seed"] == 7

    gsd_path = tmp_path / "cell.gsd"
    export_gsd(path, gsd_path)
    with gsd.hoomd.open(gsd_path) as frames:
        assert len(frames) == 3
        last = frames[2]
        bead_nm = config["units"]["b"]
        np.testing.assert_allclose(last.particles.position, last_x / bead_nm,
                                   rtol=1e-6)
        assert np.all(last.particles.diameter < 1)   # bonds show between
        n_sc = np.sum(last.bonds.typeid == 1)
        assert n_sc == last_closed.sum()
        assert np.sum(last.bonds.typeid == 0) == len(chains.bonds)
