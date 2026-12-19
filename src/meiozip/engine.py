"""The engine: overdamped Brownian dynamics, with the SC zipper and RTM.

Overdamped: friction wins over inertia, a bead has no speed of its own.
At each step it moves by its force plus a random thermal kick:

    x(t + dt) = x(t) + (D_i / kT) F dt + sqrt(2 D_i dt) xi

(x: position, nm; D_i = mobility_i x D: diffusion of bead i, nm^2/s,
D of a free bead times its mobility, 1 except for attached telomeres;
kT: thermal energy, pN nm; F: force on the bead, pN; dt: time step, s;
xi: random number, Gaussian, mean 0, variance 1, one per axis)
"""

from math import sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

from meiozip.forces import compute_forces, make_neighbours, make_params
from meiozip.telomeres import add_rtm
from meiozip.zipper import (
    make_zipper_params, pair_axis_tension, sc_neighbours, update_zipper,
)

EVENTS_PER_BLOCK = 10_000   # room for events before Python collects them
MAX_RELAXATION = 0.5        # see check_time_step


class Model(NamedTuple):
    """What does not change during a run."""
    bonds: np.ndarray
    angles: np.ndarray
    tethered: np.ndarray    # telomeres held on the envelope
    mobility: np.ndarray    # D of each bead / D, see brownian_move
    sc_pairs: np.ndarray
    sc_dsb: np.ndarray
    left: np.ndarray        # SC pair on the left, -1 if none
    right: np.ndarray


class State(NamedTuple):
    """What changes at each step."""
    x: np.ndarray             # (n_beads, 3) positions, nm
    f: np.ndarray             # (n_beads, 3) forces, pN
    tension: np.ndarray       # (n_bonds) tension of each axis bond, pN
    tension_sum: np.ndarray   # summed over the steps, for the mean
    pair_tension: np.ndarray  # mean axis tension around each SC pair, pN
    closed: np.ndarray        # SC pairs: closed or not
    permanent: np.ndarray
    pioneer: np.ndarray
    closed_steps: np.ndarray
    kick_dir: np.ndarray      # RTM, see telomeres.py
    kick_left: np.ndarray
    neighbours: tuple         # see forces.Neighbours
    events: np.ndarray        # (EVENTS_PER_BLOCK, 3) step, SC pair, code


class Motion(NamedTuple):
    dt: float           # s
    drift: float        # D / kT, nm / (pN s)
    noise: float        # sqrt(2 D dt), nm
    rtm_rate: float     # 1/s
    rtm_force: float    # pN
    rtm_steps: int


@njit(cache=True)
def seed_numba(seed):
    """Numba has its own random numbers: seed them too."""
    np.random.seed(seed)


@njit(cache=True)
def brownian_move(x, f, drift_dt, noise, mobility):
    """x(t + dt) = x(t) + (D_i / kT) F dt + sqrt(2 D_i dt) xi

    drift_dt = D dt / kT and noise = sqrt(2 D dt) are for a free bead;
    bead i has D_i = mobility[i] x D.
    """
    for i in range(len(x)):
        m = mobility[i]
        for axis in range(3):
            x[i, axis] += (m * drift_dt * f[i, axis]
                           + sqrt(m) * noise * np.random.normal())


@njit(cache=True)
def run_block(model, state, force_params, zipper_params, motion, sc_on,
              first_step, n_steps):
    """Up to n_steps steps. Stops early if the event buffer is nearly full.

    Returns (steps done, events written to state.events).
    """
    m, s = model, state
    n_events = 0
    room = len(s.events) - len(m.sc_pairs)  # one step writes at most n_pairs
    for n in range(n_steps):
        if n_events > room:
            return n, n_events
        compute_forces(s.x, m.bonds, m.angles, m.tethered, m.sc_pairs,
                       s.closed, force_params, s.neighbours, s.f, s.tension)
        add_rtm(s.x, m.tethered, s.kick_dir, s.kick_left, motion.rtm_rate,
                motion.rtm_force, motion.rtm_steps, motion.dt, s.f)
        s.tension_sum[:] += s.tension
        if sc_on:
            if zipper_params.interference:
                pair_axis_tension(s.tension, m.bonds, m.sc_pairs, len(s.x),
                                  s.pair_tension)
            n_events += update_zipper(
                s.x, m.sc_pairs, m.sc_dsb, m.left, m.right, s.pair_tension,
                s.closed, s.permanent, s.pioneer, s.closed_steps,
                zipper_params, motion.dt, first_step + n, s.events[n_events:])
        brownian_move(s.x, s.f, motion.drift * motion.dt, motion.noise,
                      m.mobility)
    return n_steps, n_events


def check_time_step(config):
    """Refuse a dt too large for the stiffest spring.

    A spring k relaxes by a share D k dt / kT of its stretch per step.
    Near 1, beads jump past the rest length; above 2 the run blows up.
    """
    physics = config["physics"]
    springs = {
        "axis.spring_pN_nm": config["axis"]["spring_pN_nm"],
        "axis.repulsion_pN_nm": config["axis"]["repulsion_pN_nm"],
        "nucleus.wall_spring_pN_nm": config["nucleus"]["wall_spring_pN_nm"],
        "telomeres.spring_pN_nm": config["telomeres"]["spring_pN_nm"],
        "sc.spring_pN_nm": config["sc"]["spring_pN_nm"],
    }
    for name, k in springs.items():
        share = (physics["bead_diffusion_nm2_s"] * k * physics["dt_s"]
                 / physics["kT_pN_nm"])
        if share > MAX_RELAXATION:
            raise ValueError(f"dt_s too large for {name}: D k dt / kT = "
                             f"{share:.2f} > {MAX_RELAXATION}")


class Engine:
    """Moves the beads of one cell, step after step."""

    def __init__(self, config, chains, x, tethered, seed):
        check_time_step(config)
        seed_numba(seed)
        physics = config["physics"]
        rtm = config["telomeres"]["rtm"]
        dt = physics["dt_s"]
        left, right = sc_neighbours(chains)
        n_beads, n_pairs = len(x), len(chains.sc_pairs)
        mobility = np.ones(n_beads)
        mobility[tethered] = config["telomeres"]["mobility"]

        self.model = Model(
            bonds=chains.bonds.astype(np.int64),
            angles=chains.angles.astype(np.int64),
            tethered=tethered.astype(np.int64),
            mobility=mobility,
            sc_pairs=chains.sc_pairs.astype(np.int64),
            sc_dsb=chains.sc_dsb,
            left=left,
            right=right,
        )
        self.state = State(
            x=np.array(x, float),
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
            neighbours=make_neighbours(n_beads),
            events=np.zeros((EVENTS_PER_BLOCK, 3), np.int64),
        )
        self.motion = Motion(
            dt=float(dt),
            drift=physics["bead_diffusion_nm2_s"] / physics["kT_pN_nm"],
            noise=sqrt(2 * physics["bead_diffusion_nm2_s"] * dt),
            rtm_rate=float(rtm["rate_per_s"]),
            rtm_force=float(rtm["force_pN"]),
            rtm_steps=max(1, round(rtm["duration_s"] / dt)),
        )
        self.force_params = make_params(config)
        self.zipper_params = make_zipper_params(config)
        self.step = 0

    @property
    def time_s(self):
        return self.step * self.motion.dt

    def advance(self, n_steps, sc_on=True):
        """Run n_steps steps.

        Returns the events (step, SC pair, code) and the mean tension of
        each axis bond over these steps, pN.
        """
        self.state.tension_sum[:] = 0.0
        events = [np.zeros((0, 3), np.int64)]
        left = n_steps
        while left > 0:
            done, n_events = run_block(
                self.model, self.state, self.force_params,
                self.zipper_params, self.motion, sc_on, self.step, left)
            events.append(self.state.events[:n_events].copy())
            self.step += done
            left -= done
        mean_tension = self.state.tension_sum / max(n_steps, 1)
        return np.concatenate(events), mean_tension
