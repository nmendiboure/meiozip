# meiozip

Brownian dynamics of yeast homologous chromosomes in meiotic prophase:
they move, pair, and are zipped together by the synaptonemal complex
(SC). The main measurement is the **tension along the chromosome axes**.

1. [The biology in a few lines](#the-biology-in-a-few-lines)
2. [Quick start](#quick-start)
3. [The model](#the-model)
4. [Equations](#equations)
5. [Parameters](#parameters)
6. [Calibration](#calibration)
7. [Outputs](#outputs)
8. [Why a home-made engine](#why-a-home-made-engine)
9. [Code](#code)

---

## The biology in a few lines

| Word | In one sentence |
|---|---|
| Homologs | The two copies of a chromosome, one from each parent. |
| DSB | A double-strand break, cut on purpose: its repair looks for the homolog and links the two. |
| Crossover (CO) | A DSB repaired by swapping arms between homologs; each pair needs at least one to separate correctly. |
| Axis | The protein backbone each chromosome is folded on, in loops. |
| SC | A protein zipper that closes between the two axes, starting from a few links. |
| Pairing | Homologous loci come close (< 200 nm: one spot under the microscope). |
| RTM | Rapid telomere movements: actin outside the nucleus drags the telomeres along the envelope. |
| Interference | A CO makes other COs nearby less likely, over µm of axis. |
| Seat-belt hypothesis | The first link pulls on both axes; that tension, spread along them, holds back the other force-sensitive events nearby, like a seat belt locking when pulled. |

**What the code asks, in short:**

| | |
|---|---|
| **Who** | 1 to 3 homolog pairs, chains of beads of 100 nm of axis. |
| **What** | How homologs pair and synapse, and how tension spreads along the axes after a first SC link. |
| **Where** | Inside a spherical nucleus (radius 1 µm), telomeres held on the envelope. |
| **When** | Meiotic prophase, minutes to hours. |
| **How** | Beads move by Brownian dynamics; SC pairs open and close at rates; the tension of every bond is saved. |
| **Why** | To test whether axis tension can explain interference (Zhang et al., 2014, Nature): compare runs with `interference.enabled` on and off. |

---

## Quick start

```bash
mamba env create -f environment.yml
mamba activate meiozip
```

| Command | What it does |
|---|---|
| `meiozip run -c configs/test.yaml` | one small cell in ~1 s: checks the installation |
| `meiozip run -c configs/yeast.yaml -s 3` | one cell, seed 3 |
| `meiozip batch -c configs/yeast.yaml -n 100 -w 8` | cells 1 to 100, 8 at a time (one per core) |
| `meiozip plot data/yeast` | the figures of all the cells of a folder |
| `pytest` | the tests |

One seed = one cell. Results go to `data/<config name>/cell_0001.h5`, ...
A batch that stops can be run again: finished cells are skipped. The same
commands are in PyCharm's Run menu (folder `.run/`).

A config only needs the values that differ from the defaults: see
`configs/test.yaml`. `configs/yeast.yaml` writes them all.

---

## The model

Each homolog is a chain of beads; one bead = 100 nm of axis. Bead *i* of
homolog A faces bead *i* of B: that is an **SC pair**, open or closed.

| Piece | Rule |
|---|---|
| Axis | Neighbour beads are held by springs; bending costs energy; beads cannot overlap. |
| Nucleus | A sphere: a bead that goes out is pushed back. |
| Telomeres | Chain ends held on the envelope, free to slide; they move slowly, except during RTM kicks. |
| DSB | One bead per pair, on one homolog; only there can a first SC link form. |
| Pioneer link | An open DSB pair closer than `d1` closes at rate `kon1`. |
| Zippering | An open pair next to a closed one, closer than `d2`, closes at rate `kon2`. |
| Unzipping | A closed pair at the end of a stretch opens at rate `koff_end` (`koff_in` inside), faster when its link is stretched. |
| Interference (option) | A stretched axis around a DSB slows its pioneer link. |

A run: a **warmup** (SC off, nothing saved), then the **run** proper (SC on,
frames saved; time 0 = end of the warmup).

---

## Equations

Units: nm, s, pN. Energies in pN·nm; kT = 4.1 pN·nm is the thermal
energy at 300 K, the size of a random kick.

### Brownian motion

Each step, every bead moves a little along its force, plus a random kick:

$$
\mathbf{x}(t+\Delta t) = \mathbf{x}(t) + \frac{D_i}{k_BT}\,\mathbf{F}_i\,\Delta t + \sqrt{2 D_i \Delta t}\;\boldsymbol{\xi}
$$

| Term | Meaning | Unit |
|---|---|---|
| **x** | position of the bead | nm |
| Δt | time step, `dt` | s |
| **F**ᵢ | sum of the forces on the bead (below) | pN |
| Dᵢ | how fast the bead diffuses: `D`, or `mobility` × `D` for an attached telomere | nm²/s |
| D/kT | how far a force of 1 pN drags the bead per second | nm/(pN·s) |
| **ξ** | 3 random numbers, mean 0, spread 1 | — |

No inertia: in the nucleus, friction wins at once ("overdamped").
Without forces, a bead's mean square displacement is 6 D t.

### Forces

Each force comes from an energy E: the bead is pushed down the slope of E.

| Force | Energy | In words |
|---|---|---|
| Axis bond | $E = \frac{k}{2}(l - b)^2$ | a spring of rest length `b` between neighbours, l their distance |
| Bending | $E = \kappa\,(1 - \cos\theta)$ | θ = angle between two bonds, 0 when straight |
| Excluded volume | $E = \frac{k_{rep}}{2}(b - d)^2$ if d < b | two beads closer than `b` push apart |
| Wall | $E = \frac{k_{wall}}{2}(r - R')^2$ if r > R′ | r = distance to the centre, R′ = `R` − `b`/2 |
| Telomere tether | $E = \frac{k}{2}(r - R')^2$ | holds an attached telomere on the envelope, free to slide |
| SC link | $E = \frac{k}{2}(d - l_0)^2$ | a spring between the two beads of a closed SC pair |
| RTM kick | $\mathbf{F} = F\,\mathbf{u}$ | `rate` times per second, a push `F` along the envelope for `tau` s |

The **tension** of an axis bond is the force of its spring:

$$
T = k\,(l - b)
$$

T > 0: stretched; T < 0: compressed. It is averaged between two saved
frames.

### From a rate to an event

A rate *k* (per second) becomes, for one step, a chance:

$$
p = 1 - e^{-k\,\Delta t}
$$

Each step, each SC pair that can change draws a random number and changes
if it is below *p*. This keeps the kinetics independent of `dt`.

### Bell law: force speeds up unbinding

A stretched SC link opens more easily (Bell, 1978, Science):

$$
k_{off}(T) = k_{off}\; e^{\,T x / k_BT}
$$

| Term | Meaning | Unit |
|---|---|---|
| k_off | rate with no force: `koff_end` or `koff_in` | 1/s |
| T | tension of the SC link, k (d − l₀) | pN |
| x | how far the link must stretch to break, `sc.x` | nm |

With x = 1 nm, a pull of 4.1 pN multiplies k_off by e ≈ 2.7.

### Interference (option)

A stretched axis slows the pioneer link at a DSB:

$$
k_{on1}(T) = k_{on1}\; e^{-T x / k_BT}
$$

T is the mean tension of the axis bonds around the DSB and x is
`interference.x`. x > 0: tension inhibits (seat belt); x < 0: tension
helps.

### Time step check

A spring k must not overshoot in one step. The run refuses a `dt` with

$$
\frac{D\,k\,\Delta t}{k_BT} > 0.5
$$

for any spring. With `yeast.yaml` it is 0.24 for the stiffest springs
(`k_wall`, telomere `k`) and 0.10 for the axis bonds, which then
fluctuate ~10 % more than they should; `dt` = 1e-4 s gives ~2.5 %.

---

## Parameters

Names are short on purpose; this table is their documentation.

**physics**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `kT` | thermal energy | pN·nm | 4.1 |
| `D` | diffusion of a free bead | nm²/s | 2.5e4 |
| `dt` | time step | s | 4.0e-4 |

**nucleus**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `R` | radius | nm | 1000 |
| `k_wall` | stiffness of the envelope | pN/nm | 0.1 |

**chromosomes**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `beads` | beads per homolog, one number per pair (1 to 3 pairs) | beads | [10, 15, 30] |
| `b` | length of axis in a bead = bond rest length | nm | 100 |
| `circular` | rings, no telomeres (then `start.shape: circular`, `telomeres.attached: none`) | — | false |

**start**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `shape` | `straight`, `circular` or `bouquet` (telomeres at the top, chromosomes hanging down) | — | bouquet |

**axis**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `k` | bond spring | pN/nm | 0.04 |
| `kappa` | bending stiffness | kT | 2.0 |
| `k_rep` | excluded volume spring | pN/nm | 0.1 |

**telomeres**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `attached` | `both`, `one` or `none` held on the envelope | — | both |
| `k` | tether spring | pN/nm | 0.1 |
| `mobility` | D of an attached telomere = `mobility` × `D` | — | 0.035 |
| `rtm.rate` | kicks per telomere | 1/s | 0.5 |
| `rtm.F` | force of a kick | pN | 2.5 |
| `rtm.tau` | duration of a kick | s | 1.0 |

**dsb**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `per_pair` | DSBs per pair, drawn at random (never on a telomere) | — | 1 |
| `beads` | DSBs chosen by hand: `[[pair, bead], ...]`, from 0 | — | [] |

**sc**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `l0` | rest length of a closed SC pair | nm | 100 |
| `k` | SC link spring | pN/nm | 0.04 |
| `d1` | a DSB pair closer than this can make a pioneer link | nm | 200 |
| `kon1` | pioneer link rate | 1/s | 0.1 |
| `d2` | a pair next to a closed one, closer than this, can zip | nm | 150 |
| `kon2` | zippering rate | 1/s | 0.05 |
| `bonus` | `kon2` × this when both neighbours are closed (fills a gap) | — | 1.0 |
| `koff_end` | opening rate at the end of a closed stretch | 1/s | 0.01 |
| `koff_in` | opening rate inside a closed stretch | 1/s | 0.0 |
| `x` | Bell length of the SC link | nm | 1.0 |
| `t_mature` | a pioneer link closed this long becomes permanent; `null` = never | s | null |

**interference**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `enabled` | axis tension changes `kon1` | — | false |
| `x` | Bell length: > 0 tension inhibits, < 0 it helps | nm | 1.0 |

**run**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `warmup` | SC off, nothing saved | s | 10 |
| `duration` | SC on, frames saved | s | 100 |
| `frames` | frames saved, evenly spaced | — | 1000 |

**output**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `gsd` | also write a GSD file for OVITO | — | true |
| `mesh` | also write the nucleus sphere (needs Blender) | — | false |

---

## Calibration

The values of `yeast.yaml` that come from data. The others are
reasonable guesses.

| Parameter | Target | Reference |
|---|---|---|
| `D` = 2.5e4 nm²/s | locus MSD ~0.02 µm² at 1 s (model: 0.016–0.020) | Herbert et al., 2017, EMBO J |
| `telomeres.mobility` = 0.035 | telomere area in 1 min without RTM (csm4Δ): 0.10–0.12 µm² (model: 0.105) | Lee et al., 2012, PLoS Genet |
| `rtm.F` = 2.5 pN | telomere area in 1 min, wild type: 1.2–2.1 µm² (model: 1.41) | Lee et al., 2012, PLoS Genet |
| `kon2` = 0.05 /s | SC growth ~67 nm/min (model: ~55) | Pollard et al., 2023, Front Cell Dev Biol |
| `kon1` = 0.1 /s | ~24 % more loci paired in 2 h (model: ~20 %); rough | Lee et al., 2012, PLoS Genet |
| `dt` = 4e-4 s | bonds ~10 % too loose, 2.4× faster than 1e-4 | numerical check |

Open point: in the model, pairing and SC growth stop rising after
~15 min, while cells pair over hours.

---

## Outputs

**One HDF5 per cell** (`cell_0001.h5`), in nm, pN and s:

| Dataset | Shape | What |
|---|---|---|
| `positions` | frames × beads × 3 | bead positions |
| `tension` | frames × bonds | axis tension, mean since the frame before |
| `sc_closed`, `sc_permanent` | frames × SC pairs | state of each SC pair |
| `time_s` | frames | time of each frame |
| `events` | rows of (step, SC pair, code) | every SC change, at the step it happens |
| `chain`, `pair`, `position`, `bead_type`, `bonds`, `angles`, `sc_pairs`, `sc_dsb`, `tethered` | — | what does not change |

The config used is saved in the file (`attrs["config"]`).

**A GSD per cell** (`cell_0001.gsd`), in beads (1 = 100 nm), to watch in
OVITO: axis and SC bonds, colour by `Charge` = pair number.

**Figures** (`meiozip plot FOLDER`, in `FOLDER/plots/`, PDF and PNG):

| Figure | Question |
|---|---|
| `pairing` | How fast do homologs pair and synapse? (all cells) |
| `distance_map` | Where along the chromosomes? (one cell) |
| `tension_map` | Where is the tension along the axes? (one cell) |
| `tension_profile` | How far does tension spread from an SC link? (all cells) |
| `msd` | How mobile are loci and telomeres? (all cells) |
| `polymer` | Are bond lengths and angles as expected? (all cells) |

---

## Why a home-made engine

| Need | Home-made Brownian dynamics | A general MD engine (HOOMD, LAMMPS) |
|---|---|---|
| Tension per bond | computed and saved every step | not given; only the net force per bead |
| SC rules (zipper, Bell, interference) | plain Python + Numba, in `zipper.py` | custom plugins inside the engine |
| Time | real seconds: no bead mass, no inertia | mass and friction to tune |
| Rates | p = 1 − e^(−k dt), every step | often checked every N steps |
| Speed | ~10 µs per step for 110 beads: ~1.5 min per simulated hour | fast, but 100 beads are too few to gain |
| Reading the code | ~1,900 lines of Python | a large framework |

---

## Code

| File | What it does |
|---|---|
| `config.py` | reads the YAML, fills the defaults, refuses wrong values |
| `chains.py` | beads, bonds, angles, SC pairs, DSBs |
| `start.py` | the starting shape |
| `forces.py` | the forces and the tension (Numba) |
| `telomeres.py` | attached telomeres and RTM kicks |
| `zipper.py` | the SC rules |
| `engine.py` | the Brownian step loop |
| `files.py` | HDF5 and GSD |
| `simulate.py` | one cell, or many in parallel |
| `plots.py` | the figures |
| `cli.py` | the `meiozip` command |
| `mesh.py` | the nucleus sphere, through Blender |

References: Bell, 1978, Science; Herbert et al., 2017, EMBO J; Koszul
et al., 2008, Cell; Lee et al., 2012, PLoS Genet; Pollard et al., 2023,
Front Cell Dev Biol; Zhang et al., 2014, Nature.
