"""Topo II gates: open on contact, switch the WCA off, close when apart."""

from pathlib import Path

import numpy as np

from meiozip.chains import make_chains
from meiozip.config import read_config
from meiozip.engine import Engine
from meiozip.forces import add_excluded_volume, make_neighbours, update_neighbours
from meiozip.start import make_start
from meiozip.telomeres import attached_telomeres
from meiozip.topo import update_gates
from meiozip.units import make_units

YEAST = Path(__file__).parent.parent / "configs" / "yeast.yaml"
NO_BONDS = np.zeros((0, 2), np.int64)
NO_PARTNER = np.full(4, -1, np.int64)


def free_beads(x):
    """Unbonded beads at x (sigma), with their neighbour list."""
    neighbours = make_neighbours(NO_BONDS, len(x))
    update_neighbours(x, neighbours)
    return neighbours


def test_open_gate_switches_the_wca_off():
    x = np.array([[0.0, 0, 0], [0.9, 0, 0]])   # overlapping a little
    neighbours = free_beads(x)
    f = np.zeros_like(x)
    assert add_excluded_volume(x, neighbours, f) > 0
    neighbours.gate[:] = [1, 0]
    f = np.zeros_like(x)
    assert add_excluded_volume(x, neighbours, f) == 0
    assert not f.any()


def test_gates_open_on_contact_only_and_close_apart():
    # 0, 1 and 2 touch each other, 3 is far away
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.5, 0.9, 0], [5.0, 0, 0]])
    neighbours = free_beads(x)
    assert update_gates(x, neighbours, NO_PARTNER, 1.0) == 1   # one per bead
    gate = neighbours.gate
    open_pair = {i for i in range(3) if gate[i] >= 0}
    assert len(open_pair) == 2 and gate[3] == -1
    i, j = sorted(open_pair)
    assert gate[i] == j and gate[j] == i
    x[j] += 3.0                                    # out of reach
    update_neighbours(x, neighbours)
    update_gates(x, neighbours, NO_PARTNER, 0.0)   # closes, opens none
    assert (gate == -1).all()


def test_no_gate_without_topo():
    x = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    neighbours = free_beads(x)
    assert update_gates(x, neighbours, NO_PARTNER, 0.0) == 0
    assert (neighbours.gate == -1).all()


def test_no_gate_inside_an_sc_pair():
    # 0 and 1 face each other in an SC pair: they touch but never open a gate
    x = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    neighbours = free_beads(x)
    partner = np.array([1, 0], np.int64)
    assert update_gates(x, neighbours, partner, 1.0) == 0
    assert (neighbours.gate == -1).all()


def test_chains_pass_only_through_gates():
    # A yeast cell with a high Topo II rate: chains pass through each
    # other, and every crossing goes through an open gate
    config = read_config(YEAST)
    config["topo"]["rate"] = 100.0
    rng = np.random.default_rng(1)
    chains = make_chains(config, rng)
    x = make_start(config, rng)
    tethered = attached_telomeres(chains, config["telomeres"]["attached"],
                                  rng)
    engine = Engine(config, chains, x, tethered, 1, check_crossings=True)
    dt_s = make_units(config).seconds(config["physics"]["dt"])
    engine.advance(round(20.0 / dt_s))
    assert engine.state.gates[0] > 0
    assert engine.state.passages[0] > 0
    assert engine.state.crossings[0] == 0
