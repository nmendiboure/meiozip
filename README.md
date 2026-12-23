# meiozip

meiozip simulates pairs of homologous chromosomes in a budding yeast
nucleus during meiotic prophase. The chromosomes move by Brownian motion,
find each other, and get zipped together by the synaptonemal complex (SC).
What we mainly want out of it is the tension along the chromosome axes,
and how it changes once the SC starts to form.

| Doc | What is in it |
|---|---|
| [docs/model.md](docs/model.md) | how the model works, the choices made, what to change when something goes wrong, every parameter |
| [docs/physics.md](docs/physics.md) | equations, units, integrator, calibration and references |

## Quick start

You need Linux or macOS (Apple silicon) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). In the
folder of the repository:

```bash
uv sync
source .venv/bin/activate
```

`uv sync` installs Python 3.14, meiozip, pytest and the exact versions of
`uv.lock` in `.venv/`. Run it again after a `git pull`. Without activating
`.venv`, put `uv run` in front of a command: `uv run meiozip ...`.

Blender is not installed by uv. Only the nucleus sphere (`-m`) needs it,
with `blender` in the `PATH`.

| Command | What it does |
|---|---|
| `meiozip run -c configs/test.yaml` | runs one small cell in about a second, to check the install |
| `meiozip run -c configs/yeast.yaml -s 3` | runs one cell with seed 3 |
| `meiozip run -c configs/yeast.yaml -p -m` | same, plus the figures of this cell and the nucleus sphere |
| `meiozip batch -c configs/yeast.yaml -n 100 -w 8` | runs cells 1 to 100, 8 at a time (one per core) |
| `meiozip plot data/yeast` | draws the figures for every cell in the folder |
| `pytest` | runs the tests |

Each seed gives a different cell. Results are written to
`data/<config name>/cell_0001.h5` and so on. If a batch is interrupted,
run the same command again and it picks up where it stopped. The same
commands are set up in PyCharm's Run menu (folder `.run/`).

Options of `run`:

| Option | What it does | Without it |
|---|---|---|
| `-p`, `--plot` | draws the figures of this cell, in `plots/cell_0001/` | no figures |
| `--plot-format png` | draws them in PNG (`pdf` or `png`); no need for `-p` | PDF |
| `-g`, `--gsd` (`--no-gsd`) | writes the GSD for OVITO, or not | `output.gsd` of the config (on by default) |
| `-m`, `--mesh` (`--no-mesh`) | writes the nucleus sphere next to the cell (needs Blender), or not | `output.mesh` of the config (off by default) |

Options of `batch`:

| Option | What it does | Without it |
|---|---|---|
| `-p 5`, `--plot 5` | draws the figures of 5 cells taken at random, in `plots/cell_0001/` and so on; 0 for none, and never more than the cells there are | 3 cells |
| `-A`, `--aggregate` | draws the figures of all the cells together, in `plots/`, like `meiozip plot` | not drawn |
| `--plot-format png` | format of these figures (`pdf` or `png`) | PDF |

A config file only has to contain the values you want to change, like
`configs/test.yaml`. `configs/yeast.yaml` lists every parameter;
[docs/model.md](docs/model.md) says what each one means
and what changes when you raise it.

## Outputs

Each cell gets one HDF5 file (`cell_0001.h5`), in nm, pN and s:

| Dataset | Shape | What |
|---|---|---|
| `positions` | frames × beads × 3 | bead positions |
| `tension` | frames × bonds | axis tension, averaged since the previous frame |
| `sc_closed`, `sc_permanent` | frames × SC pairs | state of each SC pair |
| `time_s` | frames | time of each frame |
| `events` | one row per event: (step, SC pair, code) | every SC change, at the exact step |
| `warmup/positions`, `warmup/time_s` | warmup frames × beads × 3 | the warmup, from −`t_warmup` to 0 s, left out of the figures |
| `chain`, `pair`, `position`, `bead_type`, `bonds`, `angles`, `sc_pairs`, `sc_dsb`, `tethered` | | the parts that never change |

The config used for the run is stored in the file too
(`attrs["config"]`).

Each cell also gets a GSD file (`cell_0001.gsd`) to watch in OVITO. It is
in bead units (1 = 100 nm) and contains the axis and SC bonds. It starts
with the warmup, then the run. Colour by `Charge` to tell the pairs
apart.

`meiozip plot FOLDER` writes these figures to `FOLDER/plots/`, as PDF, or
as PNG with `--plot-format png`:

| Figure | Question |
|---|---|
| `pairing` | How fast do the homologs pair and synapse? (all cells) |
| `first_link` | When does each chromosome pair get its first SC link? (all cells) |
| `distance_map` | Where along the chromosomes does it happen? (one cell) |
| `tension_map` | Where is the tension along the axes? (one cell) |
| `tension_profile` | How far does the tension spread from an SC link? (all cells) |
| `msd` | How mobile are loci and telomeres? (all cells) |
| `polymer` | Do bond lengths and angles look as expected? (all cells) |

The bands of `tension_profile` and `first_link` are 95 % confidence
intervals, with one value per cell; the band of `pairing` holds the
middle half of the cells (25 to 75 %).

## Dependencies

`pyproject.toml` gives the lowest versions meiozip accepts, `uv.lock` the
exact ones that get installed. Commit both when they change.

| Command | What it does |
|---|---|
| `uv add PACKAGE` | adds a dependency |
| `uv add --dev PACKAGE` | adds a tool for development only, like pytest |
| `uv lock --upgrade`, then `uv sync` | moves every package to its latest version |

## Code

| File | What it does |
|---|---|
| `config.py` | reads the YAML, fills in the defaults and rejects wrong values |
| `units.py` | the reduced units and every conversion |
| `chains.py` | builds the beads, bonds, angles, SC pairs and DSBs |
| `start.py` | places the chromosomes at the start |
| `forces.py` | computes the forces and the tension: WCA, FENE, bending, wall, SC (Numba) |
| `telomeres.py` | handles attached telomeres and RTM kicks |
| `zipper.py` | applies the SC rules |
| `topo.py` | opens and closes the Topo II gates |
| `engine.py` | runs the Brownian steps, holds telomeres on the envelope |
| `crossings.py` | finds bonds passing through each other (tests) |
| `files.py` | writes HDF5 and GSD |
| `simulate.py` | runs one cell, or many in parallel |
| `plots.py` | draws the figures |
| `cli.py` | the `meiozip` command |
| `mesh.py` | makes the nucleus sphere with Blender |
| `img/schemas.py` | draws the schemas of the docs (`python img/schemas.py`) |
