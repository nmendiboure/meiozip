"""The `meiozip` command: `run` one cell, `batch` many cells, `plot` them.

Each command is two functions: `add_run` declares its options, `run` does
the work.
"""

import argparse
import os
import random
import sys
from pathlib import Path

from meiozip.config import read_config
from meiozip.files import cell_path
from meiozip.plots import FORMATS, plot_cell, plot_folder
from meiozip.simulate import simulate, simulate_many


###############################################################################
# Options shared by several commands
###############################################################################

def add_config(cmd):
    cmd.add_argument("-c", "--config", type=Path, required=True,
                     metavar="YAML", help="YAML file, see configs/")


def add_output(cmd, default):
    cmd.add_argument("-o", "--output", type=Path, metavar="PATH",
                     help=f"default: {default}")


def add_plot_format(cmd, default, note):
    cmd.add_argument("--plot-format", choices=FORMATS, default=default,
                     help=f"format of the figures {note}")


def default_folder(config_path):
    """configs/yeast.yaml gives data/yeast."""
    return Path("data", config_path.stem)


###############################################################################
# meiozip run: one cell
###############################################################################

def add_run(commands):
    cmd = commands.add_parser("run", help="simulate one cell")
    add_config(cmd)
    cmd.add_argument("-s", "--seed", type=int, default=1,
                     help="cell number: another seed, another cell "
                     "(default: %(default)s)")
    add_output(cmd, "data/<config>/cell_<seed>.h5")
    cmd.add_argument("-p", "--plot", action="store_true",
                     help="draw the figures of this cell")
    add_plot_format(cmd, None, "(default: pdf); turns --plot on")
    # Not given = None: the config decides (output.gsd, output.mesh)
    on_off = argparse.BooleanOptionalAction
    cmd.add_argument("-g", "--gsd", action=on_off,
                     help="write the GSD for OVITO (default: output.gsd of "
                     "the config)")
    cmd.add_argument("-m", "--mesh", action=on_off,
                     help="write the nucleus sphere, made by Blender "
                     "(default: output.mesh of the config)")
    cmd.set_defaults(function=run)


def run(args):
    config = read_config(args.config)
    output = args.output or cell_path(default_folder(args.config), args.seed)
    simulate(config, args.seed, output, gsd=args.gsd, mesh=args.mesh)
    print(f"Saved in {output}")
    # Asking for a format is asking for the figures
    if args.plot or args.plot_format:
        written = plot_cell(output, args.plot_format or "pdf")
        print(f"Figures in {written[0].parent}")


###############################################################################
# meiozip batch: many cells
###############################################################################

def add_batch(commands):
    cmd = commands.add_parser("batch", help="simulate many cells")
    add_config(cmd)
    cmd.add_argument("-n", "--cells", type=int, required=True,
                     help="how many (seeds 1, 2, 3...)")
    add_output(cmd, "data/<config>/")
    cmd.add_argument(
        "-w", "--workers", type=int, default=os.process_cpu_count(),
        metavar="N",
        help="cells at the same time, one per process. 1 = everything in "
        "this process (for a debugger). Default: %(default)s, all the "
        "logical cores")
    cmd.add_argument("-p", "--plot", type=int, default=3, metavar="N",
                     help="draw the figures of N cells taken at random, one "
                     "folder each; 0 = none (default: %(default)s)")
    cmd.add_argument("-A", "--aggregate", action="store_true",
                     help="draw the figures of all the cells together, as "
                     "`meiozip plot`")
    add_plot_format(cmd, "pdf", "(default: %(default)s)")
    cmd.set_defaults(function=batch)


def pick_cells(folder, n_cells, n):
    """n cells at random among 1 to n_cells, all of them if n is larger.

    The same batch always gives the same cells: running it again does not
    pile up figures.
    """
    paths = [cell_path(folder, seed) for seed in range(1, n_cells + 1)]
    paths = [path for path in paths if path.exists()]   # not the failed ones
    return sorted(random.Random(0).sample(paths, min(n, len(paths))))


def batch(args):
    if args.plot < 0:
        raise ValueError("--plot must be >= 0")
    config = read_config(args.config)
    folder = args.output or default_folder(args.config)
    try:
        failed = simulate_many(config, args.cells, folder, args.workers)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue.")
    except ValueError as error:
        sys.exit(str(error))
    print(f"Saved in {folder}")

    # Figures: some cells one by one, then all together
    for path in pick_cells(folder, args.cells, args.plot):
        written = plot_cell(path, args.plot_format)
        print(f"Figures in {written[0].parent}", flush=True)
    if args.aggregate and len(failed) < args.cells:
        written = plot_folder(folder, fmt=args.plot_format)
        print(f"Figures of all the cells in {written[0].parent}")
    if failed:
        sys.exit(f"Failed cells: {failed}")


###############################################################################
# meiozip plot: the figures of a folder
###############################################################################

def add_plot(commands):
    cmd = commands.add_parser("plot", help="draw the figures of a folder")
    cmd.add_argument("folder", type=Path, help="folder of cell_*.h5")
    cmd.add_argument("-s", "--seed", type=int,
                     help="cell shown in the maps (default: the first)")
    add_plot_format(cmd, "pdf", "(default: %(default)s)")
    cmd.set_defaults(function=plot)


def plot(args):
    written = plot_folder(args.folder, args.seed, args.plot_format)
    print(f"Saved in {written[0].parent}")


###############################################################################
# Entry point
###############################################################################

def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="meiozip",
        description="Brownian dynamics of yeast homologs zipped by the "
        "synaptonemal complex")
    commands = parser.add_subparsers(required=True)
    for add_command in (add_run, add_batch, add_plot):
        add_command(commands)
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except ValueError as error:
        # A wrong config: a short message, not a traceback
        sys.exit(f"Error: {error}")
