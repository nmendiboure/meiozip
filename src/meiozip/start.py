"""Start positions of the beads, in nm, nucleus center at (0, 0, 0).

Three shapes, every bond one bead long (bead_nm):
- straight: a line, anywhere in the nucleus
- circular: a ring, anywhere in the nucleus (the only shape for rings)
- bouquet: a hairpin hanging down, both telomeres on the envelope near the
  top, on the sphere where the engine holds them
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
    anchor = room * out
    # All hang straight down (-z), side by side, so they do not cross.
    # The second arm is aside along the envelope (side at right angles
    # to out): its telomere is then only ~5 nm off the sphere.
    down = np.array([0.0, 0.0, -1.0])
    side = np.cross(down, out)
    if np.linalg.norm(side) < 1e-9:     # telomere right at the top
        side, _ = two_normals(down, rng)
    side /= np.linalg.norm(side)

    # Two arms of n // 2 beads, both telomeres at the top. If n is odd,
    # the middle bead closes the hairpin below them, as a triangle with
    # sides of one bead.
    n_arm = n // 2
    if (n_arm + 1) * bead_nm > 2 * room:
        raise ValueError(f"a chromosome of {n} beads is too long "
                         "for the bouquet")
    depth = np.arange(n_arm)[:, None] * bead_nm * down
    first_arm = anchor + depth
    second_arm = (anchor + bead_nm * side + depth)[::-1]
    middle = anchor + bead_nm * (side / 2 + (n_arm - 1 + np.sqrt(3) / 2)
                                 * down)
    # One bead aside, the second telomere is ~5 nm off the sphere:
    # bring it back on it, along its radius
    second_arm[-1] *= room / np.linalg.norm(second_arm[-1])
    if n % 2 == 0:
        return np.vstack([first_arm, second_arm])
    return np.vstack([first_arm, middle, second_arm])


SHAPES = {"straight": straight, "circular": circular, "bouquet": bouquet}


def make_start(config, rng):
    """(n_beads, 3) positions in nm, in the bead order of chains.py."""
    bead_nm = config["units"]["b"]
    # A bead center stays half a bead inside the envelope
    room = config["nucleus"]["R"] - bead_nm / 2
    shape = SHAPES[config["start"]["shape"]]

    placed = np.empty((0, 3))
    for n in config["chromosomes"]["beads"]:
        for _homolog in range(2):
            for _try in range(MAX_TRIES):
                chromosome = shape(n, bead_nm, room, rng)
                inside = (np.linalg.norm(chromosome, axis=1).max()
                          <= room * (1 + 1e-12))   # telomeres: on it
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
