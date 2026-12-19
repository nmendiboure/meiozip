"""Start positions of the beads, in nm, nucleus center at (0, 0, 0).

Three shapes, every bond at its rest length (bead_nm):
- straight: a line, anywhere in the nucleus
- circular: a ring, anywhere in the nucleus (the only shape for rings)
- bouquet: a hairpin hanging down, both telomeres on the envelope near the top
Homologs are placed apart from each other: pairing is what we simulate.
"""

import numpy as np

BOUQUET_ANGLE = 0.5   # telomeres within this angle of the top, radians (~30 deg)
MIN_GAP = 0.9         # beads of 2 chromosomes at least this x bead_nm apart
MAX_TRIES = 10_000    # random places tried per chromosome


def random_direction(rng):
    """A unit vector, any direction with the same chance."""
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def random_point(rng, radius):
    """A point anywhere in a ball, with the same chance."""
    # The cube root keeps the density even: there is more room far out
    return random_direction(rng) * radius * rng.random() ** (1 / 3)


def two_normals(direction, rng):
    """Two unit vectors at right angles to each other and to direction."""
    u = np.cross(direction, random_direction(rng))
    u /= np.linalg.norm(u)
    return u, np.cross(direction, u)


def straight(n, bead_nm, room, rng):
    """A line of n beads, centered so that it fits in a ball of radius room."""
    half = (n - 1) * bead_nm / 2
    if half > room:
        raise ValueError(f"a chromosome of {n} beads is too long "
                         "for a straight start: try bouquet")
    center = random_point(rng, room - half)
    steps = np.arange(n) * bead_nm - half
    return center + steps[:, None] * random_direction(rng)


def circular(n, bead_nm, room, rng):
    """A ring of n beads, n chords of length bead_nm."""
    radius = bead_nm / (2 * np.sin(np.pi / n))
    if radius > room:
        raise ValueError(f"a ring of {n} beads does not fit in the nucleus")
    center = random_point(rng, room - radius)
    u, v = two_normals(random_direction(rng), rng)
    angle = 2 * np.pi * np.arange(n) / n
    return center + radius * (np.cos(angle)[:, None] * u
                              + np.sin(angle)[:, None] * v)


def bouquet(n, bead_nm, room, rng):
    """A hairpin: down from the top of the envelope, one bead aside, back up."""
    # Telomere 1 near the top (+z), within BOUQUET_ANGLE
    tilt = BOUQUET_ANGLE * np.sqrt(rng.random())
    turn = 2 * np.pi * rng.random()
    out = np.array([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn),
                    np.cos(tilt)])
    anchor = (room - bead_nm / 2) * out
    # All hang straight down (-z), side by side, so they do not cross
    down = np.array([0.0, 0.0, -1.0])
    side, _ = two_normals(down, rng)

    n_down = (n + 1) // 2
    if n_down * bead_nm > 2 * room:
        raise ValueError(f"a chromosome of {n} beads is too long "
                         "for the bouquet")
    first_arm = anchor + np.arange(n_down)[:, None] * bead_nm * down
    back = np.arange(n_down - 1, n_down - 1 - (n - n_down), -1)
    second_arm = anchor + bead_nm * side + back[:, None] * bead_nm * down
    return np.vstack([first_arm, second_arm])


SHAPES = {"straight": straight, "circular": circular, "bouquet": bouquet}


def make_start(config, rng):
    """(n_beads, 3) positions in nm, in the bead order of chains.py."""
    bead_nm = config["chromosomes"]["bead_nm"]
    # A bead center stays half a bead inside the envelope
    room = config["nucleus"]["radius_nm"] - bead_nm / 2
    shape = SHAPES[config["start"]["shape"]]

    placed = np.empty((0, 3))
    for n in config["chromosomes"]["beads"]:
        for _homolog in range(2):
            for _try in range(MAX_TRIES):
                chromosome = shape(n, bead_nm, room, rng)
                inside = np.linalg.norm(chromosome, axis=1).max() <= room
                gaps = np.linalg.norm(
                    chromosome[:, None] - placed[None], axis=2)
                apart = gaps.size == 0 or gaps.min() >= MIN_GAP * bead_nm
                if inside and apart:
                    break
            else:
                raise RuntimeError("no room left for a chromosome: "
                                   "fewer beads or a bigger nucleus")
            placed = np.vstack([placed, chromosome])
    return placed
