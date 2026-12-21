# How the model works

What each piece does, the choices made, and what to change when
something goes wrong. Equations and sources are in
[physics.md](physics.md).

## The pieces

Each homolog is a chain of beads, one bead per 100 nm of axis. Bead *i*
of homolog A faces bead *i* of homolog B: an **SC pair**, open or closed.

| Piece | Rule |
|---|---|
| Axis | hard beads, bonds that never pass 130 nm, a little bending stiffness: chains never cross |
| Nucleus | a sphere; the envelope pushes back beads that touch it |
| Telomeres | the chain ends slide on the envelope and never leave it; slow, except during RTM kicks |
| DSB | one bead per pair, on one homolog; the first SC link forms only there |
| Pioneer link | an open DSB pair closer than `d1` closes at rate `kon1` |
| Zippering | an open pair next to a closed one, closer than `d2`, closes at rate `kon2` |
| Unzipping | a closed pair opens at `koff1` at the end of a stretch, `koff2` inside; faster when stretched |
| Topo II | two touching beads may pass through each other, at rate `topo.kon` (below) |
| Interference (optional) | a stretched axis slows the pioneer links nearby |

![The SC zipper](../img/zipper.svg)

## A run

| Phase | Telomeres | RTM | SC | Saved |
|---|---|---|---|---|
| Start | placed (below) | | | |
| Warmup (`run.t_warmup`) | held still | off | off | `warmup/` in the HDF5, start of the GSD |
| Run (`run.t_run`), from time 0 | slide | on | on | everything |

**Start shapes** (`start.shape`). A linear chromosome is a random walk
between its two telomeres, both on the envelope: bonds of 100 nm, inside
the nucleus, no overlap.

| Shape | Telomeres | Use |
|---|---|---|
| `bouquet` | all in a 30° cap at the top | the bouquet stage (default) |
| `walk` | anywhere, √(n − 1) beads apart, the mean end distance of a random chain | telomeres already dispersed |
| `circular` | none, rings | `chromosomes.circular: true`, `telomeres.attached: none` |

**Warmup.** 30 s. The chains relax in 5 to 10 s (radius of gyration
within 5 % of its plateau, 20 cells per shape); 30 s leaves room for
longer chains and costs under 1 % of a 1 h run.

## Topo II

Without it, the RTM winds the chains around each other, and since they
cannot cross, they end up in a tangled ball in one corner of the
nucleus.

![Topo II gate](../img/topo.svg)

| Rule | Why |
|---|---|
| Two beads closer than 112 nm (the WCA range) open a gate at rate `topo.kon`, per contact | the enzyme acts where two segments touch |
| While open, the WCA between these two beads only is off | they, and their bonds, can pass through each other; nothing else changes |
| The gate closes once they are 112 nm apart | the WCA comes back at 0, never with an overlap (which would blow up the step) |
| One gate per bead at a time | one enzyme on one segment |
| Never between the two beads of an SC pair | Topo II cuts axes, not the SC; an arm caught between two SC links gets out through an axis |

One parameter: how long a gate stays open is the time the beads take to
drift apart. Effect over 1 h (8 cells each):

| `topo.kon` | telomere spread (uniform: 90°) | chromosome centres | cost |
|---|---|---|---|
| 0 | 29° | 0.71 R, in a corner | |
| 1 /s (`yeast.yaml`) | 65° | 0.48 R | +4 % |
| 10 or 100 /s | 63–69° | 0.43 R | |

Only about 1 % of gates lead to a real passage; that is enough.

## When something goes wrong

| Symptom | Likely cause | What to change |
|---|---|---|
| `time step too large` at start | a spring too stiff for `dt` (k Δt > 0.2) | lower `physics.dt` |
| `a bead jumped more than MAX_STEP` | `dt` too large, or a chain pulled taut | lower `dt`; check chain length below |
| `an axis bond reached the FENE maximum` | a chain shorter than the nucleus pulled taut by the RTM between its telomeres; or an SC link forming far away | chains of 22 beads or more for R = 1000 nm; keep `d1`, `d2` at a few hundred nm |
| `no room` at start | nucleus too full | fewer or shorter chains, or a larger `R` |
| chromosomes tangled in a ball | no Topo II | `topo.kon: 1` |
| config error on `start.shape` | attached telomeres with `circular` | `walk` or `bouquet` |

## Parameters

Names are short: a letter for the kind of value, a number when there are
two of them.

| Name | Kind of value |
|---|---|
| `d`, `l` | distance, length of a spring (`l0` at rest, `lmax` at most) |
| `k`, `kappa` | stiffness of a spring, of a bend |
| `kon`, `koff` | rate of closing or starting, of opening |
| `t`, `F`, `n` | duration, force, number |
| `f_` | factor, no unit |
| `xbell_on`, `xbell_off` | Bell length: how much tension changes `kon1`, or `koff1` and `koff2`; 0 = not at all |

| Number | 1 | 2 |
|---|---|---|
| `d`, `kon` | pioneer link (at a DSB) | zippering (next to a closed pair) |
| `koff` | end of a stretch | inside a stretch |

`xbell_off` is in `sc`, not in `interference`: it is about the tension of
the SC link itself, and acts even with interference off.

Default values are the ones of `configs/yeast.yaml`.

| Name | What | If you raise it | Unit | yeast.yaml |
|---|---|---|---|---|
| **units** `b` | bead size, σ | coarser chains | nm | 100 |
| `kT` | thermal energy | more thermal agitation against the forces in pN | pN·nm | 4.1 |
| `D` | diffusion of a free bead | everything moves faster | nm²/s | 2.5e4 |
| **physics** `dt` | time step | faster runs, less exact, then refused | τ | 1.25e-4 (5e-5 s) |
| `integrator` | `leimkuhler_matthews` or `euler` | | | leimkuhler_matthews |
| **nucleus** `R` | radius | homologs further apart, slower pairing | nm | 1000 |
| **chromosomes** `n_beads` | beads per homolog, one number per pair (1 to 3 pairs) | longer chromosomes | | [22, 30] |
| `circular` | rings, no telomeres | | | false |
| **start** `shape` | `bouquet`, `walk` or `circular` | | | bouquet |
| **axis** `k` | FENE stiffness | stiffer axis bonds | kT/σ² | 30 |
| `lmax` | FENE maximum length, below √2 | bonds can stretch more, chains cross more easily | σ | 1.3 |
| `kappa` | bending stiffness | straighter axes | kT | 2.0 |
| **telomeres** `attached` | ends on the envelope: `both`, `one`, `none` | | | both |
| `mobility` | attached telomere D / free D | telomeres slide faster | | 0.035 |
| `rtm.kon` | kicks per telomere | more frequent kicks | 1/s | 0.5 |
| `rtm.F` | kick force | stronger kicks | pN | 2.5 |
| `rtm.t` | kick duration | longer kicks | s | 1.0 |
| **dsb** `n` | random DSBs per pair, never on a telomere | more places for a pioneer link | | 1 |
| `beads` | DSBs by hand, `[[pair, bead], ...]` from 0 | | | [] |
| **sc** `l0` | rest length of a link | closed axes further apart | nm | 100 |
| `k` | link stiffness | links pull harder | pN/nm | 0.04 |
| `d1` | a pioneer link forms closer than this | pioneer links form from further away | nm | 200 |
| `kon1` | pioneer link rate | first links form sooner | 1/s | 0.1 |
| `d2` | zippering happens closer than this, at most `d1` | the SC grows across wider gaps | nm | 150 |
| `kon2` | zippering rate | the SC grows faster | 1/s | 0.05 |
| `f_gap` | multiplies `kon2` when both neighbours are closed | gaps fill faster | | 1.0 |
| `koff1` | opening rate, end of a stretch | the SC shrinks faster from its ends | 1/s | 0.01 |
| `koff2` | opening rate, inside a stretch | more holes in the SC | 1/s | 0.0 |
| `xbell_off` | Bell length of `koff1` and `koff2` | stretched links open faster | nm | 1.0 |
| `t_perm` | a pioneer link closed this long becomes permanent; `null`: never | fewer permanent links | s | null |
| **topo** `kon` | gate openings per contact; 0 = no Topo II | chains pass through each other more often | 1/s | 1.0 |
| **interference** `enabled` | axis tension changes `kon1` | | | false |
| `xbell_on` | Bell length of `kon1` (> 0 inhibits, < 0 helps) | a stretched axis blocks pioneer links more | nm | 1.0 |
| **run** `t_warmup` | SC off, telomeres held | | s | 30 |
| `t_run` | SC on | | s | 100 |
| `n_frames` | frames saved, evenly spaced | finer time steps in the results, bigger files | | 1000 |
| **output** `gsd` | also write a GSD for OVITO | | | true |
| `mesh` | also write the nucleus sphere (Blender) | | | false |

## Why a home-made engine

The first version ran on HOOMD (project hoomd-meiosis).

| | meiozip | HOOMD, LAMMPS |
|---|---|---|
| Tension per bond | computed and saved every step | only the net force per bead |
| SC rules | plain Python and Numba (`zipper.py`) | plugins inside the engine |
| Rates | checked every step, p = 1 − e^(−k dt) | often every N steps: kinetics depend on N |
| Speed | 10 µs per step for 100 beads, 12 min per simulated hour | fast, little to gain at 100 beads |
| Code | about 2,500 lines of Python | a large framework |
