"""Simulate cells, from the config to the result files.

One seed = one cell = one HDF5 file. A run has two parts:
- warmup (run.t_warmup): the chromosomes relax, the SC stays off. In a
  bouquet start, the attached telomeres are held still, with no RTM.
  Saved apart (warmup/ in the HDF5), at the same pace as the run.
- run (run.t_run): everything is let go, the SC is on, `n_frames`
  frames are saved; time 0 is the end of the warmup
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from meiozip.chains import make_chains
from meiozip.engine import Engine
from meiozip.files import (
    append_events, cell_path, create_h5, export_gsd, read_config, write_frame,
    write_warmup_frame,
)
from meiozip.mesh import make_sphere
from meiozip.start import make_start
from meiozip.telomeres import attached_telomeres
from meiozip.units import make_units


def sphere_path(folder, config):
    """The sphere of a nucleus of radius 1000 nm: sphere_r1000nm.obj."""
    return folder / f"sphere_r{config['nucleus']['R']}nm.obj"


def simulate(config, seed, output, verbose=True, gsd=None, mesh=None):
    """Simulate one cell. Same config + same seed = same cell.

    gsd, mesh: write these files or not; None = as the config says.
    """
    gsd = config["output"]["gsd"] if gsd is None else gsd
    mesh = config["output"]["mesh"] if mesh is None else mesh
    rng = np.random.default_rng(seed)
    chains = make_chains(config, rng)
    x = make_start(config, rng)
    tethered = attached_telomeres(chains, config["telomeres"]["attached"], rng)
    engine = Engine(config, chains, x, tethered, seed)

    dt_s = make_units(config).seconds(config["physics"]["dt"])
    run = config["run"]
    n_frames = run["n_frames"]
    steps_per_frame = max(1, round(run["t_run"] / dt_s / n_frames))
    n_warmup_frames = round(run["t_warmup"] / dt_s / steps_per_frame)
    hold = config["start"]["shape"] == "bouquet"
    if verbose:
        print(f"Cell {seed}: {len(x)} beads, {chains.sc_dsb.sum()} DSBs, "
              f"{(n_warmup_frames + n_frames) * steps_per_frame} steps")

    # Write under a temporary name: a file with its final name is complete
    output.parent.mkdir(parents=True, exist_ok=True)
    unfinished = output.with_suffix(".part")
    with create_h5(unfinished, config, seed, chains, tethered,
                   n_warmup_frames) as file:
        start = time.perf_counter()
        for frame in range(n_warmup_frames):
            engine.advance(steps_per_frame, sc_on=False, hold=hold)
            write_warmup_frame(file, frame, (frame + 1 - n_warmup_frames)
                               * steps_per_frame * dt_s, engine.positions_nm)
        engine.step = 0  # time 0 = all let go, the SC is switched on
        start = time.perf_counter()
        for frame in range(n_frames):
            events, tension = engine.advance(steps_per_frame)
            write_frame(file, frame, engine.time_s, engine.positions_nm,
                        engine.state, tension)
            append_events(file, events)
            if verbose and (frame + 1) % max(n_frames // 10, 1) == 0:
                speed = engine.step / (time.perf_counter() - start)
                print(f"  {(frame + 1) / n_frames:4.0%}  t = "
                      f"{engine.time_s:.1f} s  {speed:.0f} steps/s  "
                      f"{engine.state.closed.sum()} SC pairs closed",
                      flush=True)
    unfinished.rename(output)

    if gsd:
        export_gsd(output, output.with_suffix(".gsd"))
    if mesh and not sphere_path(output.parent, config).exists():
        # In beads, like the GSD
        make_sphere(config["nucleus"]["R"]
                    / config["units"]["b"],
                    sphere_path(output.parent, config))


def simulate_many(config, n_cells, folder, workers):
    """Simulate cells 1 to n_cells, `workers` at a time. Return the failed ones.

    Those already in the folder are kept: to resume, just run it again.
    """
    todo = {}
    for seed in range(1, n_cells + 1):
        path = cell_path(folder, seed)
        if not path.exists():
            todo[seed] = path
        elif read_config(path) != config:
            # Never mix cells simulated with different settings
            raise ValueError(f"{path} was made with other settings: "
                             "delete it or use another folder")
    print(f"{n_cells - len(todo)} cells already done, {len(todo)} to "
          f"simulate, {workers} at a time", flush=True)

    failed = []
    start = time.perf_counter()

    def report(done, seed, error):
        minutes = (time.perf_counter() - start) / 60
        print(f"  {done}/{len(todo)}  cell {seed}: {error or 'done'}  "
              f"({minutes:.1f} min)", flush=True)
        if error:
            failed.append(seed)

    if workers == 1:
        # In this process: breakpoints work
        for done, (seed, path) in enumerate(todo.items(), 1):
            try:
                simulate(config, seed, path, verbose=False)
                report(done, seed, None)
            except Exception as error:
                report(done, seed, error)
        return failed

    # One core per process: else each one starts a thread per core
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(simulate, config, seed, path, False): seed
                for seed, path in todo.items()}
        try:
            for done, job in enumerate(as_completed(jobs), 1):
                report(done, jobs[job], job.exception())
        except KeyboardInterrupt:
            # Ctrl+C: without this, the pool would finish all the cells
            pool.terminate_workers()
            raise
    return failed
