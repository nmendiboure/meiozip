# meiozip

meiozip simulates pairs of homologous chromosomes in a budding yeast
nucleus during meiotic prophase. The chromosomes move by Brownian motion,
find each other, and get zipped together by the synaptonemal complex (SC).
What we mainly want out of it is the tension along the chromosome axes,
and how it changes once the SC starts to form.

## The biology in a few lines

| Word | Meaning |
|---|---|
| Homologs | The two copies of a chromosome, one from each parent. |
| DSB | A double-strand break the cell makes on purpose. Repairing it means finding the homolog, which links the two. |
| Crossover (CO) | A DSB repaired by exchanging arms between homologs. Each pair needs at least one to segregate correctly. |
| Axis | The protein backbone each chromosome is folded on, in loops. |
| SC | A protein zipper that closes between the two axes, starting from a few links. |
| Pairing | Homologous loci within 200 nm of each other, which look like a single spot under the microscope. |
| RTM | Rapid telomere movements. Actin outside the nucleus drags the telomeres along the envelope. |
| Interference | A CO makes other COs less likely nearby, over a few µm of axis. |
| Seat-belt hypothesis | The first link pulls on both axes. The tension spreads along them and holds back other force-sensitive events nearby, the way a seat belt locks when you pull on it. |

## Quick start

```bash
mamba env create -f environment.yml
mamba activate meiozip
```

| Command | What it does |
|---|---|
| `meiozip run -c configs/test.yaml` | runs one small cell in about a second, to check the install |
| `meiozip run -c configs/yeast.yaml -s 3` | runs one cell with seed 3 |
| `meiozip batch -c configs/yeast.yaml -n 100 -w 8` | runs cells 1 to 100, 8 at a time (one per core) |
| `meiozip plot data/yeast` | draws the figures for every cell in the folder |
| `pytest` | runs the tests |

Each seed gives a different cell. Results are written to
`data/<config name>/cell_0001.h5` and so on. If a batch is interrupted,
run the same command again and it picks up where it stopped. The same
commands are set up in PyCharm's Run menu (folder `.run/`).

A config file only has to contain the values you want to change, like
`configs/test.yaml`. `configs/yeast.yaml` lists every parameter.

## The model

Each homolog is a chain of beads, and one bead stands for 100 nm of axis.
Bead *i* of homolog A faces bead *i* of homolog B. We call these two beads
an SC pair, and an SC pair is either open or closed.

| Piece | Rule |
|---|---|
| Axis | Neighbouring beads are held by springs, bending costs energy, and beads can't overlap. |
| Nucleus | A sphere. A bead that crosses the envelope is pushed back in. |
| Telomeres | The chain ends sit on the envelope and can slide along it. They move slowly, except during RTM kicks. |
| DSB | One bead per pair, on one homolog. The first SC link can only form there. |
| Pioneer link | An open DSB pair closer than `d1` closes at rate `kon1`. |
| Zippering | An open pair next to a closed one and closer than `d2` closes at rate `kon2`. |
| Unzipping | A closed pair at the end of a closed stretch opens at rate `koff_end` (`koff_in` inside a stretch). It opens faster when its link is stretched. |
| Interference (optional) | When the axis around a DSB is stretched, its pioneer link forms more slowly. |

![The SC zipper: pioneer link, zippering, unzipping, Bell law](img/zipper.svg)

A run starts with a warmup, during which the SC is off and nothing is
saved. Then the SC is switched on and frames are saved. Time 0 is the end
of the warmup.

## Equations

Lengths are in nm, times in s and forces in pN, so energies are in pN·nm.
The thermal energy kT is 4.1 pN·nm at 300 K.

### Brownian motion

At every step, each bead is dragged a little by the forces acting on it,
and gets a random kick from thermal agitation:

$$
\mathbf{x}(t+\Delta t) = \mathbf{x}(t) + \frac{D_i}{k_BT}\,\mathbf{F}_i\,\Delta t + \sqrt{2 D_i \Delta t}\;\xi
$$

| Term | Meaning | Unit |
|---|---|---|
| **x** | position of the bead | nm |
| Δt | time step (`dt`) | s |
| **F**ᵢ | total force on the bead (see Forces) | pN |
| Dᵢ | diffusion coefficient of the bead: `D`, or `mobility` × `D` for an attached telomere | nm²/s |
| D/kT | how far a 1 pN force drags the bead in one second | nm/(pN·s) |
| ξ | three random numbers with mean 0 and spread 1 | |

![One Brownian step: drift along the force, plus a random kick](img/brownian.svg)

There is no inertia. At this scale friction is so strong that a bead
stops as soon as the force stops (the motion is "overdamped"). With no
force at all, the mean square displacement of a bead grows as 6 D t.

### Forces

Each force comes from an energy E, and pushes the bead toward lower E.

![The axis: bond, bending, excluded volume](img/axis.svg)

![The nucleus: envelope, telomeres, RTM kick](img/nucleus.svg)

| Force | Energy | Meaning |
|---|---|---|
| Axis bond | $E = \frac{k}{2}(l - b)^2$ | spring between neighbours; l is their distance, `b` the rest length |
| Bending | $E = \kappa\,(1 - \cos\theta)$ | θ is the angle between two consecutive bonds, 0 when straight |
| Excluded volume | $E = \frac{k_{rep}}{2}(b - d)^2$ if d < b | two beads closer than `b` push each other away |
| Wall | $E = \frac{k_{wall}}{2}(r - R')^2$ if r > R′ | r is the distance to the centre, R′ = `R` − `b`/2 |
| Telomere tether | $E = \frac{k}{2}(r - R')^2$ | keeps an attached telomere on the envelope; it can still slide |
| SC link | $E = \frac{k}{2}(d - l_0)^2$ | spring between the two beads of a closed SC pair |
| RTM kick | $\mathbf{F} = F\,\mathbf{u}$ | about `rate` times per second, a telomere is pushed with force `F` along the envelope for `tau` seconds |

The tension of an axis bond is simply the force in its spring:

$$
T = k\,(l - b)
$$

A positive T means the bond is stretched, a negative T that it is
compressed. The saved value is the average since the previous frame.

### From a rate to an event

Rates are given per second. For one step of length Δt, a rate k becomes
the probability

$$
p = 1 - e^{-k\,\Delta t}
$$

At each step, every SC pair that can change state draws a random number
and changes if it falls below p. Written this way, the kinetics do not
depend on the time step.

### Bell's law: pulling speeds up unbinding

A stretched SC link comes apart more easily (Bell, 1978, Science):

$$
k_{off}(T) = k_{off}\; e^{\,T x / k_BT}
$$

| Term | Meaning | Unit |
|---|---|---|
| k_off | opening rate with no force (`koff_end` or `koff_in`) | 1/s |
| T | tension of the SC link, k (d − l₀) | pN |
| x | how far the link has to stretch before it breaks (`sc.x`) | nm |

For example, with x = 1 nm, pulling with 4.1 pN multiplies k_off by
e ≈ 2.7.

### Interference (optional)

The same idea in reverse: tension on the axis slows down the pioneer link
at a DSB.

$$
k_{on1}(T) = k_{on1}\; e^{-T x / k_BT}
$$

Here T is the mean tension of the axis bonds around the DSB and x is
`interference.x`. With x > 0, tension inhibits new links (the seat-belt
case). With x < 0, tension helps them.

![Seat belt: axis tension around a link slows the pioneer links nearby](img/seat_belt.svg)

### Time step check

If `dt` is too large, a spring overshoots its rest length in a single
step. The run refuses to start when, for any spring k,

$$
\frac{D\,k\,\Delta t}{k_BT} > 0.5
$$

With `yeast.yaml` this ratio is 0.24 for the stiffest springs (`k_wall`
and the telomere `k`) and 0.10 for the axis bonds. At 0.10 the bonds
fluctuate about 10 % more than they should. Going down to `dt` = 1e-4 s
brings that to about 2.5 %, but the run is four times slower.

## Parameters

The names in the YAML files are kept short so they are easy to remember.
The tables below say what each one means.

**physics**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `kT` | thermal energy | pN·nm | 4.1 |
| `D` | diffusion coefficient of a free bead | nm²/s | 2.5e4 |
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
| `b` | axis length in one bead, also the bond rest length | nm | 100 |
| `circular` | ring chromosomes without telomeres (then set `start.shape: circular` and `telomeres.attached: none`) | | false |

**start**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `shape` | `straight`, `circular` or `bouquet` (telomeres at the top, chromosomes hanging down) | | bouquet |

**axis**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `k` | bond spring | pN/nm | 0.04 |
| `kappa` | bending stiffness | kT | 2.0 |
| `k_rep` | excluded volume spring | pN/nm | 0.1 |

**telomeres**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `attached` | which ends sit on the envelope: `both`, `one` or `none` | | both |
| `k` | tether spring | pN/nm | 0.1 |
| `mobility` | an attached telomere diffuses with `mobility` × `D` | | 0.035 |
| `rtm.rate` | kicks per telomere | 1/s | 0.5 |
| `rtm.F` | force of a kick | pN | 2.5 |
| `rtm.tau` | duration of a kick | s | 1.0 |

**dsb**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `per_pair` | DSBs per pair, placed at random (never on a telomere) | | 1 |
| `beads` | DSBs placed by hand, as `[[pair, bead], ...]` counted from 0 | | [] |

**sc**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `l0` | rest length of a closed SC pair | nm | 100 |
| `k` | SC link spring | pN/nm | 0.04 |
| `d1` | a DSB pair closer than this can form a pioneer link | nm | 200 |
| `kon1` | pioneer link rate | 1/s | 0.1 |
| `d2` | a pair next to a closed one and closer than this can zip | nm | 150 |
| `kon2` | zippering rate | 1/s | 0.05 |
| `bonus` | `kon2` is multiplied by this when both neighbours are closed (filling a gap) | | 1.0 |
| `koff_end` | opening rate at the end of a closed stretch | 1/s | 0.01 |
| `koff_in` | opening rate inside a closed stretch | 1/s | 0.0 |
| `x` | Bell length of the SC link | nm | 1.0 |
| `t_mature` | a pioneer link that stays closed this long becomes permanent (`null` means never) | s | null |

**interference**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `enabled` | let axis tension change `kon1` | | false |
| `x` | Bell length (x > 0: tension inhibits, x < 0: it helps) | nm | 1.0 |

**run**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `warmup` | time with the SC off, not saved | s | 10 |
| `duration` | time with the SC on, saved | s | 100 |
| `frames` | number of frames saved, evenly spaced | | 1000 |

**output**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `gsd` | also write a GSD file for OVITO | | true |
| `mesh` | also write the nucleus sphere (needs Blender) | | false |

## Calibration

These values in `yeast.yaml` were fitted to measurements. The rest are
educated guesses for now.

| Parameter | Target (model result in brackets) | Reference |
|---|---|---|
| `D` = 2.5e4 nm²/s | locus MSD of about 0.02 µm² at 1 s (0.016 to 0.020) | Herbert et al., 2017, EMBO J |
| `telomeres.mobility` = 0.035 | area covered by a telomere in 1 min without RTM, in csm4Δ: 0.10 to 0.12 µm² (0.105) | Lee et al., 2012, PLoS Genet |
| `rtm.F` = 2.5 pN | same area in wild type: 1.2 to 2.1 µm² (1.41) | Lee et al., 2012, PLoS Genet |
| `kon2` = 0.05 /s | SC growth of about 67 nm/min (about 55) | Pollard et al., 2023, Front Cell Dev Biol |
| `kon1` = 0.1 /s | about 24 % more loci paired over 2 h (about 20 %), a rough fit | Lee et al., 2012, PLoS Genet |
| `dt` = 4e-4 s | bonds about 10 % too loose, 4 times faster than 1e-4 s | our own check |

One thing does not match yet. In the model, pairing and SC growth level
off after about 15 min, whereas real cells keep pairing for hours.

## Outputs

Each cell gets one HDF5 file (`cell_0001.h5`), in nm, pN and s:

| Dataset | Shape | What |
|---|---|---|
| `positions` | frames × beads × 3 | bead positions |
| `tension` | frames × bonds | axis tension, averaged since the previous frame |
| `sc_closed`, `sc_permanent` | frames × SC pairs | state of each SC pair |
| `time_s` | frames | time of each frame |
| `events` | one row per event: (step, SC pair, code) | every SC change, at the exact step |
| `chain`, `pair`, `position`, `bead_type`, `bonds`, `angles`, `sc_pairs`, `sc_dsb`, `tethered` | | the parts that never change |

The config used for the run is stored in the file too
(`attrs["config"]`).

Each cell also gets a GSD file (`cell_0001.gsd`) to watch in OVITO. It is
in bead units (1 = 100 nm) and contains the axis and SC bonds. Colour by
`Charge` to tell the pairs apart.

`meiozip plot FOLDER` writes these figures to `FOLDER/plots/`, as PDF and
PNG:

| Figure | Question |
|---|---|
| `pairing` | How fast do the homologs pair and synapse? (all cells) |
| `distance_map` | Where along the chromosomes does it happen? (one cell) |
| `tension_map` | Where is the tension along the axes? (one cell) |
| `tension_profile` | How far does the tension spread from an SC link? (all cells) |
| `msd` | How mobile are loci and telomeres? (all cells) |
| `polymer` | Do bond lengths and angles look as expected? (all cells) |

## Why a home-made engine

We first built this on HOOMD (project hoomd-meiosis) and kept running
into the same limits. Here is how the two compare.

| | meiozip | General MD engine (HOOMD, LAMMPS) |
|---|---|---|
| Tension per bond | computed and saved at every step | not available, only the net force on each bead |
| SC rules (zipper, Bell, interference) | plain Python and Numba in `zipper.py` | custom plugins inside the engine |
| Time | real seconds, with no bead mass or inertia | a mass and a friction to tune |
| Rates | turned into p = 1 − e^(−k dt) and checked every step | often checked every N steps, so the kinetics depend on N |
| Speed | about 10 µs per step for 110 beads, so 1.5 min per simulated hour | fast, but with 100 beads there is little to gain |
| Size of the code | about 1,900 lines of Python | a large framework |

## Code

| File | What it does |
|---|---|
| `config.py` | reads the YAML, fills in the defaults and rejects wrong values |
| `chains.py` | builds the beads, bonds, angles, SC pairs and DSBs |
| `start.py` | places the chromosomes at the start |
| `forces.py` | computes the forces and the tension (Numba) |
| `telomeres.py` | handles attached telomeres and RTM kicks |
| `zipper.py` | applies the SC rules |
| `engine.py` | runs the Brownian steps |
| `files.py` | writes HDF5 and GSD |
| `simulate.py` | runs one cell, or many in parallel |
| `plots.py` | draws the figures |
| `cli.py` | the `meiozip` command |
| `mesh.py` | makes the nucleus sphere with Blender |
| `img/schemas.py` | draws the schemas of this README (`python img/schemas.py`) |
