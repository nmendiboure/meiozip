# Physics and biology

The equations, the units and where the numbers come from. How the
pieces work together is in [model.md](model.md).

## Biology words

| Word | Meaning |
|---|---|
| Homologs | The two copies of a chromosome, one from each parent. |
| Axis | The protein backbone each chromosome is folded on, in loops. |
| DSB | A double-strand break the cell makes on purpose. Repairing it means finding the homolog. |
| Crossover (CO) | A DSB repaired by exchanging arms between homologs. Each pair needs at least one. |
| SC | Synaptonemal complex: a protein zipper that closes between the two axes, starting from a few links. |
| Pairing | Homologous loci within 200 nm, one spot under the microscope. |
| RTM | Rapid telomere movements: actin outside the nucleus drags the telomeres along the envelope. |
| Bouquet | All telomeres gathered in one sector of the envelope, near the spindle pole body (Trelles-Sticken et al., 1999, J Cell Sci). |
| Topo II | Topoisomerase II: cuts one DNA segment, lets another through, seals the cut. |
| Interference | A CO makes other COs less likely nearby, over a few µm of axis. |
| Seat belt | Hypothesis: the tension of a first link spreads along the axes and holds back other links nearby. |

## Units

The config and the outputs are in nm, s and pN. Inside, the engine uses
reduced units, the usual ones for polymer models. Only `axis` and
`physics.dt` are given in reduced units in the config. `units.py` does
every conversion.

| Unit | Value | Set by |
|---|---|---|
| length σ | one bead, 100 nm | `units.b` |
| energy | kT = 4.1 pN·nm | `units.kT` |
| time τ = b²/D | 0.4 s: a free bead diffuses its own size | `units.b`, `units.D` |
| force kT/σ | 0.041 pN | |
| rate 1/τ | 2.5 /s | |

## Motion

Each step, a bead drifts along the force on it and gets a random kick:

$$
\mathbf{x}(t+\Delta t) = \mathbf{x}(t) + \frac{D_i}{k_BT}\,\mathbf{F}_i\,\Delta t + \sqrt{2 D_i \Delta t}\;\xi
$$

| Term | Meaning |
|---|---|
| **F**ᵢ | total force on the bead (pN) |
| Dᵢ | `D`, or `mobility` × `D` for an attached telomere (nm²/s) |
| Δt | `dt` × τ (s) |
| ξ | three random numbers, mean 0, spread 1 |

![One Brownian step](../img/brownian.svg)

| Choice | Why |
|---|---|
| Overdamped (no mass, no inertia) | friction erases a bead's speed in picoseconds, ten million times shorter than a step (Ermak et al., 1978, J Chem Phys). Langevin would add a mass to tune, for nothing. |
| Attached telomere put back on the sphere R − b/2 after each step | it slides freely along the envelope and never leaves it |
| Leimkuhler–Matthews integrator (`physics.integrator`) | same cost and same diffusion as Euler, but bond fluctuations right (Leimkuhler et al., 2013, Appl Math Res Express) |

The two integrators differ only in the kick: Euler draws a new ξ each
step, Leimkuhler–Matthews uses the mean of two successive draws. Error
on the bond length spread, against the exact Boltzmann value:

| `dt` (τ) | Euler | Leimkuhler–Matthews | time per simulated hour |
|---|---|---|---|
| 1.25e-4 | +8.9 % | +0.3 % | 12 min |
| 6.25e-5 | +4.7 % | +0.4 % | 24 min |

## Forces

Each force comes from an energy E and pushes toward lower E. Energies
in kT, distances in σ. The axis is a Kremer–Grest chain (Kremer et al.,
1990, J Chem Phys).

| Force | Energy | Acts on |
|---|---|---|
| Excluded volume (WCA) | 4[(1/d)¹² − (1/d)⁶] + 1 if d < 2^(1/6) | every pair of beads, bonded or not: hard beads, cut at 112 nm, 1 kT at contact (Weeks et al., 1971, J Chem Phys) |
| Axis bond (FENE) | −(k lmax²/2) ln(1 − (l/lmax)²) | neighbours on an axis; never longer than `lmax` = 130 nm; rest 95 nm with the WCA |
| Bending | κ (1 − cos θ) | three beads in a row; θ = 0 straight; κ = 2 kT gives a persistence length of about 150 nm |
| Wall | WCA(R + 1/2 − r) | a bead and the envelope, as if a bead touched it from outside |
| SC link | (k/2)(d − l0)² | the two beads of a closed SC pair; rests at about 106 nm with their WCA |
| RTM kick | force F along the envelope | a telomere, `rtm.kon` times per second, for `rtm.t` seconds |

![The axis: bond, bending, excluded volume](../img/axis.svg)

![The nucleus: envelope, telomeres, RTM kick](../img/nucleus.svg)

The **tension** of an axis bond is the net force along it (FENE pull
minus WCA push): positive when stretched. Saved in pN, averaged since
the previous frame.

## Why chains never cross

Two bonds can only cross if four beads squeeze closer than σ against the
WCA. The lowest energy of a crossing, both bonds pulled with a tension T:

| `lmax` | T = 0 | 1 pN | 2.5 pN (RTM) | 5 pN | crossings measured (3 cells × 1 h) |
|---|---|---|---|---|---|
| 1.5 σ (standard Kremer–Grest) | 75 kT | 59 | 38 | 18 | 0 to 12 per cell |
| 1.3 σ (meiozip) | 122 kT | 109 | 91 | 70 | 0 |

`lmax` must stay below √2 σ (the config refuses more). `crossings.py`
finds every crossing, step by step (`Engine(check_crossings=True)`, used
in the tests).

This holds at the pN scale of the RTM. A chain too short to reach
across the telomere sphere can be pulled taut between its two attached
telomeres, and then the tension has no limit. With R = 1000 nm, chains
need 22 beads or more.

## Rates and the Bell law

A rate k (1/s) becomes, for one step, the probability p = 1 − e^(−k Δt).
Every SC pair and every Topo II contact draws against it each step, so
the kinetics do not depend on `dt`.

A stretched SC link opens faster (Bell, 1978, Science), and with
interference on, a stretched axis slows a pioneer link down:

| Rate | Formula | T | x |
|---|---|---|---|
| SC opening | koff × e^(T x / kT) | tension of the link, k (d − l0) | `sc.xbell_off` |
| Pioneer link | kon1 × e^(−T x / kT) | mean axis tension around the DSB | `interference.xbell_on` (> 0 inhibits, < 0 helps) |

With x = 1 nm, 4.1 pN multiplies the rate by e ≈ 2.7.

![Seat belt](../img/seat_belt.svg)

## Time step

A spring k corrects a share k Δt of its stretch per step (reduced
units). The run refuses to start if k Δt > 0.2 for any spring. The
stiffest is the axis bond at rest, k ≈ 1 260 kT/σ²: 0.16 at
`dt` = 1.25e-4 τ (5e-5 s). A larger `dt` does not work: at 2.5e-4 τ,
cells stop within a minute.

## Calibration

| Parameter | Target | Model | Reference |
|---|---|---|---|
| `D` = 2.5e4 nm²/s | locus MSD (2D) 0.02 µm² at 1 s | 0.011 | Herbert et al., 2017, EMBO J |
| `telomeres.mobility` = 0.035 | 1 min area of a telomere without RTM (csm4Δ): 0.10–0.12 µm² | 0.105 | Lee et al., 2012, PLoS Genet |
| `rtm.F` = 2.5 pN | the same in wild type: 1.2–2.1 µm² | 1.41 | Lee et al., 2012, PLoS Genet |
| `kon2` = 0.05 /s | SC growth 67 nm/min (12–165) | about 55 | Pollard et al., 2023, Front Cell Dev Biol |
| `kon1` = 0.1 /s | pairing +12 %/h | rough | Lee et al., 2012, PLoS Genet |

Most fits come from the previous engine (harmonic bonds, chains of 10
to 30 beads) and are being redone. Other values are educated guesses.
In the model, pairing and SC growth level off after about 15 min, while
real cells keep pairing for hours.
