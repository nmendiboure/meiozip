"""The engine: overdamped Brownian dynamics of the beads.

Inside, everything is in reduced units: sigma, kT, tau (see units.py).
The equations are in docs/physics.md.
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

MAX_STEP = 0.2              # sigma: a longer step stops the run
MAX_RELAXATION = 0.2        # largest k dt of a spring, see check_time_step
WCA_STIFFNESS = 456.0       # kT / sigma^2, WCA curvature at contact
EVENTS_PER_BLOCK = 10_000   # room for events before Python collects them
CROSSINGS_KEPT = 1000       # crossings kept in detail (step, bond, bond)


###############################################################################
# Data: what is fixed, what moves, how it moves
###############################################################################

class Model(NamedTuple):
    """What does not change during a run."""
    bonds: np.ndarray
    angles: np.ndarray
    tethered: np.ndarray    # telomeres held on the envelope
    mobility: np.ndarray    # D of each bead / D of a free bead
    held: np.ndarray        # the same, but 0 for attached telomeres
    sc_pairs: np.ndarray
    sc_dsb: np.ndarray      # True if the SC pair holds a DSB
    partner: np.ndarray     # the bead facing each bead in its SC pair
    left: np.ndarray        # SC pair on the left, -1 if none
    right: np.ndarray


class State(NamedTuple):
    """What changes at each step."""
    # Beads
    x: np.ndarray             # (n_beads, 3) positions
    f: np.ndarray             # (n_beads, 3) forces
    xi: np.ndarray            # (n_beads, 3) next random draw, see lm_move
    neighbours: tuple         # see forces.Neighbours
    # Tension
    tension: np.ndarray       # (n_bonds) tension of each axis bond
    tension_sum: np.ndarray   # summed over the steps, for the mean
    pair_tension: np.ndarray  # mean axis tension around each SC pair
    # SC pairs
    closed: np.ndarray
    permanent: np.ndarray
    pioneer: np.ndarray
    closed_steps: np.ndarray  # steps since the pair closed
    events: np.ndarray        # (EVENTS_PER_BLOCK, 3) step, SC pair, code
    # RTM kicks, see telomeres.py
    kick_dir: np.ndarray
    kick_left: np.ndarray
    # Counters, arrays of one number so that Numba can change them
    gates: np.ndarray         # Topo II gates opened
    passages: np.ndarray      # bonds that crossed through a gate
    crossings: np.ndarray     # bonds that crossed elsewhere: an error
    crossed: np.ndarray       # (CROSSINGS_KEPT, 3) step, bond, bond
    x_before: np.ndarray      # positions before the move, for crossings


class Motion(NamedTuple):
    """How the beads move."""
    dt: float             # time step, tau
    noise: float          # size of a thermal kick, sqrt(2 dt), sigma
    use_lm: bool          # Leimkuhler-Matthews, else Euler
    tether_radius: float  # attached telomeres stay on this sphere, sigma
    rtm_kon: float        # RTM kicks per telomere, 1 / tau
    rtm_force: float      # kT / sigma
    rtm_steps: int        # length of a kick
    topo_open: float      # chance per step that a contact opens a gate


###############################################################################
# Random numbers
###############################################################################

@njit(cache=True)
def seed_numba(seed):
    """Numba has its own random numbers: seed them too."""
    np.random.seed(seed)


@njit(cache=True)
def draw_normal(a):
    """Fill a with Gaussian draws (mean 0, variance 1)."""
    for i in range(a.shape[0]):
        for axis in range(a.shape[1]):
            a[i, axis] = np.random.normal()


###############################################################################
# Integrators: move the beads by one step
#
# x: positions, f: forces, noise = sqrt(2 dt), m: mobility of the bead
# (1 for a free bead, less for an attached telomere, 0 if held still)
###############################################################################

@njit(cache=True)
def check_step(step2):
    """Stop the run if a bead moved too far: the forces are too large for
    dt. step2: squared length of its step."""
    if step2 > MAX_STEP * MAX_STEP:
        raise ValueError("a bead jumped more than MAX_STEP in one step: "
                         "the time step is too large")


@njit(cache=True)
def euler_move(x, f, dt, noise, mobility):
    """Euler: x(t + dt) = x(t) + m F dt + sqrt(2 m dt) xi"""
    for i in range(len(x)):
        m = mobility[i]
        step2 = 0.0
        for axis in range(3):
            # Drift along the force, plus a random thermal kick
            step = m * dt * f[i, axis] + sqrt(m) * noise * np.random.normal()
            x[i, axis] += step
            step2 += step * step
        check_step(step2)


@njit(cache=True)
def lm_move(x, f, dt, noise, mobility, xi):
    """Leimkuhler-Matthews: Euler, but with a smoother kick.

    x(t + dt) = x(t) + m F dt + sqrt(2 m dt) (xi_n + xi_n+1) / 2
    Same cost and same diffusion, much smaller error on the bond lengths.
    """
    for i in range(len(x)):
        m = mobility[i]
        step2 = 0.0
        for axis in range(3):
            # The kick is the mean of the last draw and of a new one
            new = np.random.normal()
            step = (m * dt * f[i, axis]
                    + sqrt(m) * noise * 0.5 * (xi[i, axis] + new))
            xi[i, axis] = new   # kept for the next step
            x[i, axis] += step
            step2 += step * step
        check_step(step2)


@njit(cache=True)
def stay_on_envelope(x, tethered, radius):
    """Put the attached telomeres back on their sphere after a move.

    They only move along the radius: their slide on the envelope is kept.
    """
    for i in tethered:
        r = sqrt(x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2)
        for axis in range(3):
            x[i, axis] *= radius / r


###############################################################################
# Main loop
###############################################################################

@njit(cache=True)
def log_crossings(model, state, step):
    """Count the bonds that crossed during this step (used by the tests).

    Through a Topo II gate it is a passage; elsewhere it is an error, and
    we keep which bonds and when.
    """
    s = state
    kept = s.crossings[0]
    found = s.crossed[min(kept, len(s.crossed)):, 1:]
    new = count_crossings(s.x_before, s.x, model.bonds, found)
    errors = new - min(new, len(found))   # no room left: counted as errors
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


@njit(cache=True)
def run_block(model, state, force_params, zipper_params, motion, sc_on,
              hold, check, first_step, n_steps):
    """Run up to n_steps steps; stop early if the event buffer is full.

    hold: keep the attached telomeres still, without RTM (warmup)
    check: count the bonds that cross, slower (tests)
    Returns (steps done, events written to state.events).
    """
    m, s = model, state
    mobility = m.held if hold else m.mobility
    n_events = 0
    room = len(s.events) - len(m.sc_pairs)  # one step writes at most n_pairs
    for n in range(n_steps):
        if n_events > room:
            return n, n_events

        # 1. Forces, and the tension they put on the axes
        compute_forces(s.x, m.bonds, m.angles, m.sc_pairs, s.closed,
                       force_params, s.neighbours, s.f, s.tension)
        if not hold:
            add_rtm(s.x, m.tethered, s.kick_dir, s.kick_left,
                    motion.rtm_kon, motion.rtm_force, motion.rtm_steps,
                    motion.dt, s.f)
        s.tension_sum[:] += s.tension

        # 2. Random events: Topo II gates, then SC pairs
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

        # 3. Move the beads
        if check:
            s.x_before[:] = s.x
        if motion.use_lm:
            lm_move(s.x, s.f, motion.dt, motion.noise, mobility, s.xi)
        else:
            euler_move(s.x, s.f, motion.dt, motion.noise, mobility)
        stay_on_envelope(s.x, m.tethered, motion.tether_radius)
        if check:
            log_crossings(m, s, first_step + n)
    return n_steps, n_events


###############################################################################
# Setup, from the config
###############################################################################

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


def bond_stiffness(k, lmax):
    """Stiffness of an axis bond (FENE + WCA) at rest, kT / sigma^2."""
    def tension(d):
        return fene(d, k, lmax)[1] - wca(d)[1]

    # Rest length: where the tension is 0, found by halving the interval
    short, long = 0.8, 1.0
    for _ in range(60):
        middle = (short + long) / 2
        if tension(middle) < 0:
            short = middle
        else:
            long = middle
    # Stiffness: slope of the tension there
    h = 1e-6
    return (tension(short + h) - tension(short - h)) / (2 * h)


def check_time_step(config, params):
    """Refuse a dt too large for the stiffest spring.

    Each step corrects a share k dt of the stretch of a spring k. Near 1,
    beads jump past the rest length; above 2, the run blows up.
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


def make_model(config, chains, tethered):
    left, right = sc_neighbours(chains)
    # Attached telomeres are slower, and do not move at all when held
    mobility = np.ones(len(chains.chain))
    mobility[tethered] = config["telomeres"]["mobility"]
    held = mobility.copy()
    held[tethered] = 0.0
    return Model(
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


def make_state(x, model):
    """Beads at x (sigma), every SC pair open."""
    n_beads, n_bonds = len(x), len(model.bonds)
    n_pairs, n_tethered = len(model.sc_pairs), len(model.tethered)
    return State(
        x=x,
        f=np.zeros((n_beads, 3)),
        xi=np.zeros((n_beads, 3)),
        neighbours=make_neighbours(model.bonds, n_beads),
        tension=np.zeros(n_bonds),
        tension_sum=np.zeros(n_bonds),
        pair_tension=np.zeros(n_pairs),
        closed=np.zeros(n_pairs, bool),
        permanent=np.zeros(n_pairs, bool),
        pioneer=np.zeros(n_pairs, bool),
        closed_steps=np.zeros(n_pairs, np.int64),
        events=np.zeros((EVENTS_PER_BLOCK, 3), np.int64),
        kick_dir=np.zeros((n_tethered, 3)),
        kick_left=np.zeros(n_tethered, np.int64),
        gates=np.zeros(1, np.int64),
        passages=np.zeros(1, np.int64),
        crossings=np.zeros(1, np.int64),
        crossed=np.zeros((CROSSINGS_KEPT, 3), np.int64),
        x_before=np.zeros((n_beads, 3)),
    )


def make_motion(config, units):
    dt = float(config["physics"]["dt"])
    rtm = config["telomeres"]["rtm"]
    return Motion(
        dt=dt,
        noise=sqrt(2 * dt),
        use_lm=config["physics"]["integrator"] == "leimkuhler_matthews",
        # Bead centers stay half a bead inside the envelope
        tether_radius=units.length(config["nucleus"]["R"]) - 0.5,
        rtm_kon=units.rate(rtm["kon"]),
        rtm_force=units.force(rtm["F"]),
        rtm_steps=max(1, round(units.time(rtm["t"]) / dt)),
        topo_open=1.0 - exp(-units.rate(config["topo"]["kon"]) * dt),
    )


###############################################################################
# The engine
###############################################################################

class Engine:
    """Moves the beads of one cell. What goes in and out is in nm, s, pN."""

    def __init__(self, config, chains, x_nm, tethered, seed,
                 check_crossings=False):
        self.units = make_units(config)
        self.force_params = make_force_params(config, self.units)
        check_time_step(config, self.force_params)
        self.zipper_params = make_zipper_params(config, self.units)
        self.motion = make_motion(config, self.units)
        self.model = make_model(config, chains, tethered)
        self.state = make_state(self.units.length(np.array(x_nm, float)),
                                self.model)
        self.check_crossings = check_crossings
        self.step = 0

        seed_numba(seed)
        if self.motion.use_lm:
            draw_normal(self.state.xi)    # the first draw of lm_move

    @property
    def time_s(self):
        return self.units.seconds(self.step * self.motion.dt)

    @property
    def positions_nm(self):
        return self.units.nm(self.state.x)

    def advance(self, n_steps, sc_on=True, hold=False):
        """Run n_steps steps. hold: attached telomeres kept still, no RTM.

        Returns the SC events (step, SC pair, code) and the mean tension
        of each axis bond over these steps, pN.
        """
        self.state.tension_sum[:] = 0.0
        events = [np.zeros((0, 3), np.int64)]
        left = n_steps
        # Several blocks if the event buffer fills up on the way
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
