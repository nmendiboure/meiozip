"""Simulate cells, from the config to the result files.

One seed = one cell = one HDF5 file.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from meiozip.chains import make_chains
from meiozip.engine import Engine
from meiozip.files import (
    append_events, cell_path, create_h5, export_gsd, saved_config,
    write_frame, write_warmup,
)
from meiozip.mesh import make_sphere
from meiozip.start import make_start
from meiozip.telomeres import attached_telomeres
from meiozip.units import make_units


###############################################################################
# One cell
###############################################################################

def sphere_path(folder, config):
    """The sphere of a nucleus of radius 1000 nm: sphere_r1000nm.obj."""
    return folder / f"sphere_r{config['nucleus']['R']}nm.obj"


def run_warmup(engine, file, n_frames, steps_per_frame, hold):
    """Relax the chromosomes, SC off. The warmup ends at time 0."""
    dt_s = engine.units.seconds(engine.motion.dt)
    for frame in range(n_frames):
        engine.advance(steps_per_frame, sc_on=False, hold=hold)
        time_s = (frame + 1 - n_frames) * steps_per_frame * dt_s
        write_warmup(file, frame, time_s, engine.positions_nm)
    engine.step = 0


def run_cell(engine, file, n_frames, steps_per_frame, verbose):
    """The run itself, SC on. Saves each frame and the SC events."""
    start = time.perf_counter()
    for frame in range(n_frames):
        events, tension = engine.advance(steps_per_frame)
        write_frame(file, frame, engine.time_s, engine.positions_nm,
                    engine.state, tension)
        append_events(file, events)
        # Show the progress every 10 %
        if verbose and (frame + 1) % max(n_frames // 10, 1) == 0:
            speed = engine.step / (time.perf_counter() - start)
            print(f"  {(frame + 1) / n_frames:4.0%}  t = "
                  f"{engine.time_s:.1f} s  {speed:.0f} steps/s  "
                  f"{engine.state.closed.sum()} SC pairs closed",
                  flush=True)


def simulate(config, seed, output, verbose=True, gsd=None, mesh=None):
    """Simulate one cell. Same config + same seed = same cell.

    gsd, mesh: write these files or not; None = as the config says.
    """
    gsd = config["output"]["gsd"] if gsd is None else gsd
    mesh = config["output"]["mesh"] if mesh is None else mesh

    # The cell: beads, start positions, attached telomeres
    rng = np.random.default_rng(seed)
    chains = make_chains(config, rng)
    x = make_start(config, rng)
    tethered = attached_telomeres(chains, config["telomeres"]["attached"], rng)
    engine = Engine(config, chains, x, tethered, seed)

    # Steps between two frames, the same for the warmup and the run
    dt_s = make_units(config).seconds(config["physics"]["dt"])
    run = config["run"]
    n_frames = run["n_frames"]
    steps_per_frame = max(1, round(run["t_run"] / dt_s / n_frames))
    n_warmup = round(run["t_warmup"] / dt_s / steps_per_frame)
    # A bouquet stays gathered during the warmup
    hold = config["start"]["shape"] == "bouquet"
    if verbose:
        print(f"Cell {seed}: {len(x)} beads, {chains.sc_dsb.sum()} DSBs, "
              f"{(n_warmup + n_frames) * steps_per_frame} steps")

    # Write under a temporary name: a file with its final name is complete
    output.parent.mkdir(parents=True, exist_ok=True)
    unfinished = output.with_suffix(".part")
    with create_h5(unfinished, config, seed, chains, tethered,
                   n_warmup) as file:
        run_warmup(engine, file, n_warmup, steps_per_frame, hold)
        run_cell(engine, file, n_frames, steps_per_frame, verbose)
    unfinished.rename(output)

    if gsd:
        export_gsd(output, output.with_suffix(".gsd"))
    sphere = sphere_path(output.parent, config)
    if mesh and not sphere.exists():
        # In beads, like the GSD
        make_sphere(config["nucleus"]["R"] / config["units"]["b"], sphere)


###############################################################################
# Many cells
###############################################################################

def cells_to_do(config, n_cells, folder):
    """{seed: path} of the cells 1 to n_cells not simulated yet."""
    todo = {}
    for seed in range(1, n_cells + 1):
        path = cell_path(folder, seed)
        if not path.exists():
            todo[seed] = path
        elif saved_config(path) != config:
            # Never mix cells simulated with different settings
            raise ValueError(f"{path} was made with other settings: "
                             "delete it or use another folder")
    return todo


def simulate_many(config, n_cells, folder, workers):
    """Simulate cells 1 to n_cells, `workers` at a time. Return the failed
    ones. Cells already done are kept: to resume, just run it again."""
    todo = cells_to_do(config, n_cells, folder)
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

    # One worker: everything in this process, so that breakpoints work
    if workers == 1:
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
