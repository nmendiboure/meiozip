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
| Axis | A Kremer–Grest chain: hard beads that can't overlap, bonds that can't stretch past `R0`, and bending costs energy. Chains never pass through each other. |
| Nucleus | A sphere. The envelope pushes back beads that touch it. |
| Telomeres | The chain ends sit on the envelope and can slide along it, never leaving it. They move slowly, except during RTM kicks. |
| DSB | One bead per pair, on one homolog. The first SC link can only form there. |
| Pioneer link | An open DSB pair closer than `d1` closes at rate `kon1`. |
| Zippering | An open pair next to a closed one and closer than `d2` closes at rate `kon2`. |
| Unzipping | A closed pair at the end of a closed stretch opens at rate `koff_end` (`koff_in` inside a stretch). It opens faster when its link is stretched. |
| Interference (optional) | When the axis around a DSB is stretched, its pioneer link forms more slowly. |

![The SC zipper: pioneer link, zippering, unzipping, Bell law](img/zipper.svg)

A chromosome starts as a random walk between its two telomeres, both
on the envelope: each bead one bead from the one before, in a random
direction, inside the nucleus and overlapping no other bead. In a
`walk` start the two telomeres are anywhere, √(n − 1) beads apart (the
mean distance between the ends of a random chain of n beads, so the
chain starts neither stretched nor folded up). In a `bouquet` start
every telomere is in a cap of 30° at the top of the envelope: in yeast,
telomeres disperse over the envelope when meiosis starts, then gather
near the spindle pole body, the bouquet, before dispersing again
(Trelles-Sticken et al., 1999, J Cell Sci). The bouquet itself plays at
most a minor role in pairing compared with the RTM (Lee et al., 2012,
PLoS Genet).

A run starts with a warmup, during which the SC is off. The attached
telomeres are held still and get no RTM kick, so the chromosomes relax
hanging from them. At time 0 everything is let go: the
telomeres slide, RTM starts and the SC is switched on. The warmup is
saved too, apart from the run (see Outputs).

## Equations

The config and the outputs are in nm, s and pN (energies in pN·nm; the
thermal energy kT is 4.1 pN·nm at 300 K). Inside, the engine computes in
reduced units, the usual ones for polymer models:

| Unit | Value | Set by |
|---|---|---|
| length σ | one bead, 100 nm | `units.b` |
| energy | kT = 4.1 pN·nm | `units.kT` |
| time τ = b²/D | 0.4 s, the time a free bead takes to diffuse its own size | `units.b`, `units.D` |
| force kT/σ | 0.041 pN | |
| rate 1/τ | 2.5 /s | |

The polymer (`axis`, `physics.dt`) is given in reduced units in the
config, the biology (nucleus, telomeres, SC, durations) in nm, s and pN.
`units.py` holds every conversion.

### Brownian motion

At every step, each bead is dragged a little by the forces acting on it,
and gets a random kick from thermal agitation:

$$
\mathbf{x}(t+\Delta t) = \mathbf{x}(t) + \frac{D_i}{k_BT}\,\mathbf{F}_i\,\Delta t + \sqrt{2 D_i \Delta t}\;\xi
$$

| Term | Meaning | Unit |
|---|---|---|
| **x** | position of the bead | nm |
| Δt | time step (`dt` × τ) | s |
| **F**ᵢ | total force on the bead (see Forces) | pN |
| Dᵢ | diffusion coefficient of the bead: `D`, or `mobility` × `D` for an attached telomere | nm²/s |
| D/kT | how far a 1 pN force drags the bead in one second | nm/(pN·s) |
| ξ | three random numbers with mean 0 and spread 1 | |

![One Brownian step: drift along the force, plus a random kick](img/brownian.svg)

There is no inertia. At this scale friction is so strong that a bead
forgets its speed in a few picoseconds, ten million times less than a
step (the motion is "overdamped", Ermak et al., 1978, J Chem Phys). With
no force at all, the mean square displacement of a bead grows as 6 D t.
In reduced units the step reads x += mᵢ F Δt + √(2 mᵢ Δt) ξ, with mᵢ = 1,
or `mobility` for an attached telomere.

After each step, an attached telomere is put back on its sphere, at
R − b/2 from the centre (its surface touches the envelope). It moves
along its radius only, so its slide along the envelope is kept: it is
free in 2D on the sphere and never leaves it (a constraint, like RATTLE
on a sphere in HOOMD-blue).

### Forces

Each force comes from an energy E, and pushes the bead toward lower E.

![The axis: bond, bending, excluded volume](img/axis.svg)

![The nucleus: envelope, telomeres, RTM kick](img/nucleus.svg)

The axis is the Kremer–Grest bead-spring chain (Kremer et al., 1990,
J Chem Phys), the standard model of polymer simulation. Energies in kT,
distances in σ:

| Force | Energy | Meaning |
|---|---|---|
| Excluded volume (WCA) | $E = 4\left[(1/d)^{12} - (1/d)^{6}\right] + 1$ if d < 2^(1/6) | hard beads: any two beads (bonded or not) closer than 112 nm push apart; 1 kT at contact (Weeks et al., 1971, J Chem Phys) |
| Axis bond (FENE) | $E = -\frac{k R_0^2}{2}\ln\left(1 - (l/R_0)^2\right)$ | between neighbours; soft when short, infinitely stiff at `R0`: l never goes past 130 nm. With the WCA, the rest length is 0.95 σ |
| Bending | $E = \kappa\,(1 - \cos\theta)$ | θ is the angle between two consecutive bonds, 0 when straight |
| Wall | $E = \mathrm{WCA}(R + 1/2 - r)$ | r: distance to the centre; the envelope pushes like a bead touching it from outside |
| SC link | $E = \frac{k}{2}(d - l_0)^2$ | spring between the two beads of a closed SC pair |
| RTM kick | $\mathbf{F} = F\,\mathbf{u}$ | about `rate` times per second, a telomere is pushed with force `F` along the envelope for `tau` seconds |

The tension of an axis bond is the net force along it, FENE pull minus
WCA push. It is 0 at rest, positive when the bond is stretched, negative
when it is compressed. The saved value, in pN, is the average since the
previous frame.

### Why chains never cross

Two bonds can only pass through each other if, at some moment, they
touch. For hard beads of size σ, this needs bonds of at least √2 σ =
141 nm (two bonds crossing at their middles, with their four end beads
σ apart). The FENE bond never reaches 130 nm, so the only way through is
to squeeze the four end beads to 92 nm of each other against the WCA.
The lowest energy of such a crossing, when both bonds are pulled with a
tension T:

| `R0` | T = 0 | 1 pN | 2.5 pN (RTM) | 5 pN |
|---|---|---|---|---|
| 1.5 σ (Kremer–Grest) | 75 kT | 59 kT | 38 kT | 18 kT |
| 1.3 σ (meiozip) | 122 kT | 109 kT | 91 kT | 70 kT |

At 70 kT the chance is about e⁻⁷⁰: never. The usual `R0` = 1.5 σ would
lose half its barrier under the RTM pull. Measured over 1 h in 3
`yeast.yaml` cells, with every step checked: `R0` = 1.5 σ gives 0 to 12
crossings per cell, 1.3 σ none. The config refuses an `R0` of
√2 or more. `crossings.py` checks it: it finds every pair of bonds that
pass through each other during a step (`Engine(check_crossings=True)`,
used in the tests).

This holds while the tension stays at the pN scale of the RTM. A chain
shorter than the nucleus, with both telomeres attached, can be pulled
taut by the RTM between its telomeres; the envelope carries the outward
part of the pull, so the tension then has no limit and the run stops at
the FENE maximum. With R = 1000 nm, a chain of 22 beads or more (21
bonds of 95 nm) reaches across the telomere sphere and cannot be taut:
`yeast.yaml` uses 22 and 30 beads.

### Topo II (optional)

Topoisomerase II lets one DNA segment pass through another: it cuts
one, lets the other through and seals the cut. In the model, two beads
that touch (closer than the WCA range, 112 nm; bonded beads left out)
open a gate at the rate `topo.rate`, per contact. While the gate is
open, the WCA between these two beads is off: they, and their bonds,
can pass through each other. The gate closes when the two beads are out
of reach again, so the WCA never comes back between beads that overlap.
A bead has at most one gate at a time. There is never a gate between
the two beads of an SC pair: Topo II cuts the axes, not the SC, so an
arm caught between two SC links gets out through one of the axes.

There is one parameter: how long a gate stays open is not chosen, it is
the time the two beads take to drift apart, about τ. `topo.rate` = 0
(the default) means no Topo II. `yeast.yaml` uses 1/s: in 8 cells of
1 h, it is enough to undo the windings left by the RTM (telomere
spread 65° instead of 29°, chromosome centres at 0.48 R instead of
0.71 R); 10 and 100/s give about the same. With `check_crossings`, the crossings
through a gate are counted apart, as passages (`state.passages`): all
the others are still errors.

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
step. In reduced units a spring k corrects a share k Δt of its stretch
per step, and the run refuses to start when, for any spring,

$$
k\,\Delta t > 0.2
$$

The stiffest is the axis bond at rest (FENE + WCA, k ≈ 1 240 kT/σ²):
0.16 with `dt` = 1.25e-4 τ (5e-5 s).

`physics.integrator` picks how a step is made. Both cost the same
and give the same diffusion; they differ only in the random kick
(see `engine.py`). Leimkuhler–Matthews (Leimkuhler et al., 2013, Appl
Math Res Express), the default, uses the mean of two successive draws
and keeps the bond fluctuations right; Euler–Maruyama widens them a
little. Against the exact Boltzmann distribution (mean 95.5 nm, spread
2.88 nm), the error on the spread:

| `dt` (τ) | Euler | Leimkuhler–Matthews | time per simulated hour |
|---|---|---|---|
| 1.25e-4 | +8.9 % | +0.3 % | 12 min |
| 6.25e-5 | +4.7 % | +0.4 % | 24 min |

A larger `dt` does not help: at 2.5e-4 τ both stop within a minute in a
`yeast.yaml` cell, the beads pressed together making the WCA too stiff.

During a run, a bond reaching `R0`, a bead through the envelope or a
bead jumping more than 0.2 σ in one step stops the run with an error.

## Parameters

The names in the YAML files are kept short so they are easy to remember.
The tables below say what each one means.

**units** (the base of the reduced units)

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `b` | size of a bead (σ): axis length in one bead | nm | 100 |
| `kT` | thermal energy | pN·nm | 4.1 |
| `D` | diffusion coefficient of a free bead | nm²/s | 2.5e4 |

**physics**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `dt` | time step | τ | 1.25e-4 (5e-5 s) |
| `integrator` | step scheme: `leimkuhler_matthews` or `euler` | – | `leimkuhler_matthews` |

**nucleus**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `R` | radius | nm | 1000 |

**chromosomes**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `beads` | beads per homolog, one number per pair (1 to 3 pairs) | beads | [22, 30] |
| `circular` | ring chromosomes without telomeres (then set `start.shape: circular` and `telomeres.attached: none`) | | false |

**start**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `shape` | `walk` (telomeres anywhere on the envelope), `bouquet` (all telomeres in a cap at the top) or `circular` (rings, no telomeres). Attached telomeres need `walk` or `bouquet` | | bouquet |

**axis**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `k` | FENE stiffness (Kremer–Grest value) | kT/σ² | 30 |
| `R0` | FENE maximum bond length, between 1 and √2 | σ | 1.3 |
| `kappa` | bending stiffness; persistence length `kappa` × bond length | kT | 2.0 |

**telomeres**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `attached` | which ends sit on the envelope: `both`, `one` or `none` | | both |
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

**topo**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `rate` | Topo II gate openings per contact between two beads; 0 = no Topo II | 1/s | 1.0 |

**run**

| Name | What | Unit | yeast.yaml |
|---|---|---|---|
| `warmup` | time with the SC off (bouquet held), saved apart | s | 30 |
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

These fits were made with the previous engine (harmonic bonds and soft
beads). The Kremer–Grest engine moves the chains differently, so they
have to be checked again.

The warmup of 30 s comes from the relaxation of the chromosomes with
their telomeres held (20 cells for each start, `yeast.yaml`). The
radius of gyration starts at 80–85 % of its plateau (270 nm for 22
beads, 330 nm for 30) and is within 5 % of it after 5 s for 22 beads
and 10 s for 30, for both `walk` and `bouquet`. 30 s leaves room for
longer chains and costs less than 1 % of a 1 h run. None of the 40
cells stopped or crossed in 120 s of warmup and 30 s of run.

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
| `warmup/positions`, `warmup/time_s` | warmup frames × beads × 3 | the warmup, from −`warmup` to 0 s, left out of the figures |
| `chain`, `pair`, `position`, `bead_type`, `bonds`, `angles`, `sc_pairs`, `sc_dsb`, `tethered` | | the parts that never change |

The config used for the run is stored in the file too
(`attrs["config"]`).

Each cell also gets a GSD file (`cell_0001.gsd`) to watch in OVITO. It is
in bead units (1 = 100 nm) and contains the axis and SC bonds. It starts
with the warmup, then the run. Colour by `Charge` to tell the pairs
apart.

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
| Time | Brownian, no bead mass or inertia; reduced units inside, seconds outside | a mass and a friction to tune |
| Rates | turned into p = 1 − e^(−k dt) and checked every step | often checked every N steps, so the kinetics depend on N |
| Speed | about 10 µs per step for 110 beads, so 12 min per simulated hour | fast, but with 100 beads there is little to gain |
| Size of the code | about 1,900 lines of Python | a large framework |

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
| `img/schemas.py` | draws the schemas of this README (`python img/schemas.py`) |
