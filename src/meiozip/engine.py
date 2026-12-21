"""The engine: overdamped Brownian dynamics, with the SC zipper and RTM.

Reduced units (units.py): lengths in sigma, energies in kT, times in
tau = b^2 / D. Overdamped: friction wins over inertia (a bead forgets
its speed in picoseconds), so a bead has no speed of its own. At each
step it moves by its force plus a random thermal kick (Ermak et al.,
1978, J Chem Phys):

    x(t + dt) = x(t) + m_i F dt + sqrt(2 m_i dt) xi

(x: position, sigma; m_i: mobility of bead i, 1 except for attached
telomeres, slowed by the envelope; F: force on the bead, kT / sigma;
dt: time step, tau; xi: random number, Gaussian, mean 0, variance 1,
one per axis). In physical units this is x += (D_i / kT) F dt +
sqrt(2 D_i dt) xi, with D_i = m_i D. This is the Euler-Maruyama
scheme (physics.integrator: euler). The default, Leimkuhler-Matthews
(Leimkuhler et al., 2013, Appl Math Res Express), makes the same step,
but the kick is the mean of two draws, this step's and the next one's,

    x(t + dt) = x(t) + m_i F dt + sqrt(2 m_i dt) (xi_n + xi_n+1) / 2

Over many steps the beads diffuse as much as with Euler, but the error
of the step on where they sit (the spread of a bond length, say) is
much smaller: of order dt^2 instead of dt. The cost is the same.

Attached telomeres are then put back on their sphere, radius R - 1/2:
they slide along the envelope and never leave it. With topo.kon > 0,
Topo II lets touching beads pass through each other (topo.py).
"""

from math import exp, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

from meiozip.crossings import count_crossings
from meiozip.forces import (
    compute_forces, fene, make_neighbours, wca, ForceParams,
)
from meiozip.telomeres import add_rtm
from meiozip.topo import through_gate, update_gates
from meiozip.units import make_units
from meiozip.zipper import (
    make_zipper_params, pair_axis_tension, sc_neighbours, update_zipper,
)

EVENTS_PER_BLOCK = 10_000   # room for events before Python collects them
MAX_RELAXATION = 0.2        # see check_time_step
MAX_STEP = 0.2              # sigma: a longer step stops the run, see move
CROSSINGS_KEPT = 1000       # crossings kept in detail (step, bond, bond)
WCA_STIFFNESS = 456.0       # kT / sigma^2, WCA curvature at contact


class Model(NamedTuple):
    """What does not change during a run."""
    bonds: np.ndarray
    angles: np.ndarray
    tethered: np.ndarray    # telomeres held on the envelope
    mobility: np.ndarray    # D of each bead / D, see euler_move
    held: np.ndarray        # the same, 0 for attached telomeres: held still
    sc_pairs: np.ndarray
    sc_dsb: np.ndarray
    partner: np.ndarray     # the bead facing each bead in its SC pair
    left: np.ndarray        # SC pair on the left, -1 if none
    right: np.ndarray


class State(NamedTuple):
    """What changes at each step. Reduced units: sigma, kT / sigma."""
    x: np.ndarray             # (n_beads, 3) positions
    f: np.ndarray             # (n_beads, 3) forces
    tension: np.ndarray       # (n_bonds) tension of each axis bond
    tension_sum: np.ndarray   # summed over the steps, for the mean
    pair_tension: np.ndarray  # mean axis tension around each SC pair
    closed: np.ndarray        # SC pairs: closed or not
    permanent: np.ndarray
    pioneer: np.ndarray
    closed_steps: np.ndarray
    kick_dir: np.ndarray      # RTM, see telomeres.py
    kick_left: np.ndarray
    neighbours: tuple         # see forces.Neighbours
    events: np.ndarray        # (EVENTS_PER_BLOCK, 3) step, SC pair, code
    x_before: np.ndarray      # positions before the move, for crossings
    crossings: np.ndarray     # (1,) bond crossings counted so far, not
                              # counting the Topo II passages
    crossed: np.ndarray       # (CROSSINGS_KEPT, 3) step, bond, bond
    passages: np.ndarray      # (1,) bond crossings through a Topo II gate
    gates: np.ndarray         # (1,) Topo II gates opened so far
    xi: np.ndarray            # (n_beads, 3) next random draw, see
                              # leimkuhler_matthews_move


class Motion(NamedTuple):
    """Reduced units: tau, sigma, kT / sigma."""
    dt: float             # tau
    noise: float          # sqrt(2 dt), sigma
    tether_radius: float  # attached telomeres stay on this sphere, sigma
    rtm_kon: float        # 1 / tau
    rtm_force: float      # kT / sigma
    rtm_steps: int
    leimkuhler_matthews: bool  # else Euler-Maruyama
    topo_open: float      # chance per step that a contact opens a gate


@njit(cache=True)
def seed_numba(seed):
    """Numba has its own random numbers: seed them too."""
    np.random.seed(seed)


@njit(cache=True)
def draw_normal(a):
    """Fill a with Gaussian draws (mean 0, variance 1), from Numba's own
    random numbers."""
    for i in range(a.shape[0]):
        for axis in range(a.shape[1]):
            a[i, axis] = np.random.normal()


@njit(cache=True)
def euler_move(x, f, dt, noise, mobility):
    """Euler-Maruyama: x(t + dt) = x(t) + m_i F dt + sqrt(2 m_i dt) xi

    noise = sqrt(2 dt) is for a free bead; bead i has mobility m_i.
    A step longer than MAX_STEP means forces far too large for dt:
    the run stops rather than go on wrong.
    """
    for i in range(len(x)):
        m = mobility[i]
        step2 = 0.0
        for axis in range(3):
            step = m * dt * f[i, axis] + sqrt(m) * noise * np.random.normal()
            x[i, axis] += step
            step2 += step * step
        if step2 > MAX_STEP * MAX_STEP:
            raise ValueError("a bead jumped more than MAX_STEP in one step: "
                             "the time step is too large")


@njit(cache=True)
def leimkuhler_matthews_move(x, f, dt, noise, mobility, xi):
    """Leimkuhler-Matthews:
    x(t + dt) = x(t) + m_i F dt + sqrt(2 m_i dt) (xi_n + xi_n+1) / 2

    noise = sqrt(2 dt) is for a free bead; bead i has mobility m_i.
    xi holds xi_n, drawn at the step before; it is replaced by xi_n+1.
    Same stop as euler_move for a step longer than MAX_STEP.
    """
    for i in range(len(x)):
        m = mobility[i]
        step2 = 0.0
        for axis in range(3):
            new = np.random.normal()
            step = (m * dt * f[i, axis]
                    + sqrt(m) * noise * 0.5 * (xi[i, axis] + new))
            xi[i, axis] = new
            x[i, axis] += step
            step2 += step * step
        if step2 > MAX_STEP * MAX_STEP:
            raise ValueError("a bead jumped more than MAX_STEP in one step: "
                             "the time step is too large")


@njit(cache=True)
def stay_on_envelope(x, tethered, radius):
    """Put each attached telomere back on the sphere of this radius.

    The bead moves along its radius only: its slide along the envelope
    is kept (a manifold constraint, as RATTLE in HOOMD-blue).
    """
    for i in tethered:
        r = sqrt(x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2)
        for axis in range(3):
            x[i, axis] *= radius / r


@njit(cache=True)
def run_block(model, state, force_params, zipper_params, motion, sc_on,
              hold, check, first_step, n_steps):
    """Up to n_steps steps. Stops early if the event buffer is nearly full.

    hold: attached telomeres do not move and get no RTM kick (the
    bouquet held during the warmup).
    check: count the axis bonds passing through each other at each step
    (crossings.py), slower; for tests.

    Returns (steps done, events written to state.events).
    """
    m, s = model, state
    n_events = 0
    room = len(s.events) - len(m.sc_pairs)  # one step writes at most n_pairs
    for n in range(n_steps):
        if n_events > room:
            return n, n_events
        compute_forces(s.x, m.bonds, m.angles, m.sc_pairs, s.closed,
                       force_params, s.neighbours, s.f, s.tension)
        if not hold:
            add_rtm(s.x, m.tethered, s.kick_dir, s.kick_left,
                    motion.rtm_kon, motion.rtm_force, motion.rtm_steps,
                    motion.dt, s.f)
        s.tension_sum[:] += s.tension
        if motion.topo_open > 0.0:
            s.gates[0] += update_gates(s.x, s.neighbours, m.partner,
                                       motion.topo_open)
        if sc_on:
            if zipper_params.interference:
                pair_axis_tension(s.tension, m.bonds, m.sc_pairs, len(s.x),
                                  s.pair_tension)
            n_events += update_zipper(
                s.x, m.sc_pairs, m.sc_dsb, m.left, m.right, s.pair_tension,
                s.closed, s.permanent, s.pioneer, s.closed_steps,
                zipper_params, motion.dt, first_step + n, s.events[n_events:])
        if check:
            s.x_before[:] = s.x
        mobility = m.held if hold else m.mobility
        if motion.leimkuhler_matthews:
            leimkuhler_matthews_move(s.x, s.f, motion.dt, motion.noise,
                                     mobility, s.xi)
        else:
            euler_move(s.x, s.f, motion.dt, motion.noise, mobility)
        stay_on_envelope(s.x, m.tethered, motion.tether_radius)
        if check:
            count_step_crossings(m, s, first_step + n)
    return n_steps, n_events


@njit(cache=True)
def count_step_crossings(model, state, step):
    """Count the bond crossings of this step (crossings.py).

    Those through an open Topo II gate are passages; the others, which
    should never happen, are crossings, kept in detail in state.crossed.
    """
    s = state
    kept = s.crossings[0]
    found = s.crossed[min(kept, len(s.crossed)):, 1:]
    new = count_crossings(s.x_before, s.x, model.bonds, found)
    errors = new - min(new, len(found))   # not kept: counted as crossings
    for k in range(min(new, len(found))):
        b1, b2 = found[k, 0], found[k, 1]
        if through_gate(model.bonds, s.neighbours.gate, b1, b2):
            s.passages[0] += 1
        else:
            s.crossed[kept + errors, 0] = step
            s.crossed[kept + errors, 1] = b1
            s.crossed[kept + errors, 2] = b2
            errors += 1
    s.crossings[0] += errors


def bond_stiffness(k, lmax):
    """Stiffness of an axis bond (FENE + WCA) at its rest length, kT / sigma^2.

    The rest length is where the FENE pull equals the WCA push (bisection);
    the stiffness is the slope of the tension there.
    """
    def tension(d):
        return fene(d, k, lmax)[1] - wca(d)[1]

    short, long = 0.8, 1.0
    for _ in range(60):
        middle = (short + long) / 2
        if tension(middle) < 0:
            short = middle
        else:
            long = middle
    h = 1e-6
    return (tension(short + h) - tension(short - h)) / (2 * h)


def make_force_params(config, units):
    axis, sc = config["axis"], config["sc"]
    return ForceParams(
        fene_k=float(axis["k"]),
        fene_lmax=float(axis["lmax"]),
        bending=float(axis["kappa"]),
        wall_radius=units.length(config["nucleus"]["R"]),
        sc_k=units.stiffness(sc["k"]),
        sc_l0=units.length(sc["l0"]),
    )


def check_time_step(config, params):
    """Refuse a dt too large for the stiffest spring.

    A spring k relaxes by a share k dt of its stretch per step (reduced
    units). Near 1, beads jump past the rest length; above 2 the run
    blows up. Below MAX_RELAXATION the motion is followed closely.
    """
    dt = config["physics"]["dt"]
    springs = {
        "axis bond (FENE + WCA)": bond_stiffness(params.fene_k,
                                                 params.fene_lmax),
        "WCA at contact": WCA_STIFFNESS,
        "sc.k": params.sc_k,
    }
    for name, k in springs.items():
        if k * dt > MAX_RELAXATION:
            raise ValueError(f"physics.dt too large for the {name}: "
                             f"k dt = {k * dt:.2f} > {MAX_RELAXATION}")


class Engine:
    """Moves the beads of one cell, step after step.

    Inside, reduced units; what comes out is in nm, s and pN.
    """

    def __init__(self, config, chains, x_nm, tethered, seed,
                 check_crossings=False):
        self.units = units = make_units(config)
        self.force_params = make_force_params(config, units)
        check_time_step(config, self.force_params)
        seed_numba(seed)
        rtm = config["telomeres"]["rtm"]
        dt = float(config["physics"]["dt"])
        left, right = sc_neighbours(chains)
        n_beads, n_pairs = len(x_nm), len(chains.sc_pairs)
        mobility = np.ones(n_beads)
        mobility[tethered] = config["telomeres"]["mobility"]
        held = mobility.copy()
        held[tethered] = 0.0

        self.model = Model(
            bonds=chains.bonds.astype(np.int64),
            angles=chains.angles.astype(np.int64),
            tethered=tethered.astype(np.int64),
            mobility=mobility,
            held=held,
            sc_pairs=chains.sc_pairs.astype(np.int64),
            sc_dsb=chains.sc_dsb,
            partner=chains.partner.astype(np.int64),
            left=left,
            right=right,
        )
        self.state = State(
            x=units.length(np.array(x_nm, float)),
            f=np.zeros((n_beads, 3)),
            tension=np.zeros(len(chains.bonds)),
            tension_sum=np.zeros(len(chains.bonds)),
            pair_tension=np.zeros(n_pairs),
            closed=np.zeros(n_pairs, bool),
            permanent=np.zeros(n_pairs, bool),
            pioneer=np.zeros(n_pairs, bool),
            closed_steps=np.zeros(n_pairs, np.int64),
            kick_dir=np.zeros((len(tethered), 3)),
            kick_left=np.zeros(len(tethered), np.int64),
            neighbours=make_neighbours(self.model.bonds, n_beads),
            events=np.zeros((EVENTS_PER_BLOCK, 3), np.int64),
            x_before=np.zeros((n_beads, 3)),
            crossings=np.zeros(1, np.int64),
            crossed=np.zeros((CROSSINGS_KEPT, 3), np.int64),
            xi=np.zeros((n_beads, 3)),
            passages=np.zeros(1, np.int64),
            gates=np.zeros(1, np.int64),
        )
        self.check_crossings = check_crossings
        self.motion = Motion(
            dt=dt,
            noise=sqrt(2 * dt),
            tether_radius=self.force_params.wall_radius - 0.5,
            rtm_kon=units.rate(rtm["kon"]),
            rtm_force=units.force(rtm["F"]),
            rtm_steps=max(1, round(units.time(rtm["t"]) / dt)),
            leimkuhler_matthews=(config["physics"]["integrator"]
                                 == "leimkuhler_matthews"),
            topo_open=1.0 - exp(-units.rate(config["topo"]["kon"]) * dt),
        )
        if self.motion.leimkuhler_matthews:
            draw_normal(self.state.xi)    # the first xi_n
        self.zipper_params = make_zipper_params(config, units)
        self.step = 0

    @property
    def time_s(self):
        return self.units.seconds(self.step * self.motion.dt)

    @property
    def positions_nm(self):
        return self.units.nm(self.state.x)

    def advance(self, n_steps, sc_on=True, hold=False):
        """Run n_steps steps. hold: attached telomeres held still, no RTM.

        Returns the events (step, SC pair, code) and the mean tension of
        each axis bond over these steps, pN.
        """
        self.state.tension_sum[:] = 0.0
        events = [np.zeros((0, 3), np.int64)]
        left = n_steps
        while left > 0:
            done, n_events = run_block(
                self.model, self.state, self.force_params,
                self.zipper_params, self.motion, sc_on, hold,
                self.check_crossings, self.step, left)
            events.append(self.state.events[:n_events].copy())
            self.step += done
            left -= done
        mean_tension = self.state.tension_sum / max(n_steps, 1)
        return np.concatenate(events), self.units.pN(mean_tension)
