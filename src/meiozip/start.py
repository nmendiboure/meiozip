"""Start positions of the beads, in nm, nucleus center at (0, 0, 0).

Three shapes, every bond one bead long (bead_nm):
- walk: both telomeres on the envelope, anywhere, as far apart as the
  two ends of a random chain of the same length; between them, a
  random walk inside the nucleus
- bouquet: the same, with every telomere in a small cap at the top of
  the envelope (the bouquet, near the spindle pole body: Trelles-Sticken
  et al., 1999, J Cell Sci)
- circular: a ring, anywhere in the nucleus (the only shape for rings)
Telomeres sit on the sphere where the engine holds attached ones,
radius R - b / 2. No two beads overlap, inside a chromosome or between
two. Homologs are placed independently: pairing is what we simulate.
"""

import numpy as np

BOUQUET_ANGLE = 0.5   # telomeres within this angle of the top, radians (~30 deg)
MIN_GAP = 0.9         # two beads at least this x bead_nm apart
MAX_TRIES = 1000      # chromosomes tried before giving up
STEP_TRIES = 50       # directions tried for each bead of a walk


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


def free(point, beads, gap):
    """True if point is at least gap from every bead."""
    return len(beads) == 0 or np.min(np.linalg.norm(beads - point, axis=1)) >= gap


def walk(first, last, n, bead_nm, room, placed, rng):
    """n beads from telomere first to telomere last, bonds of bead_nm.

    A random walk: each bead one bead_nm from the one before, in a random
    direction, kept if it is inside the nucleus, overlaps nothing and
    can still reach last with the bonds left. The bead before last is
    put on the circle of points one bead_nm from both its neighbours.
    Returns None if the walk gets stuck.
    """
    gap = MIN_GAP * bead_nm
    beads = [first]
    for k in range(1, n - 1):
        left = n - 1 - k          # bonds from this bead to last
        others = np.vstack([placed, np.reshape(beads[:-1], (-1, 3)), [last]])
        for _ in range(STEP_TRIES):
            if left > 1:
                point = beads[-1] + bead_nm * random_direction(rng)
                # (left - 0.1) bonds: some slack, so that the walk can
                # always end on last
                reach = np.linalg.norm(point - last) <= (left - 0.1) * bead_nm
            else:
                point = on_circle(beads[-1], last, bead_nm, rng)
                reach = True
            if (reach and np.linalg.norm(point) <= room
                    and free(point, others, gap)):
                beads.append(point)
                break
        else:
            return None
    beads.append(last)
    return np.array(beads)


def on_circle(a, b, bead_nm, rng):
    """A point one bead_nm from both a and b (they are < 2 bead_nm apart)."""
    middle = (a + b) / 2
    half = np.linalg.norm(b - a) / 2
    radius = np.sqrt(max(bead_nm ** 2 - half ** 2, 0.0))
    u, v = two_normals((b - a) / (2 * half), rng)
    angle = 2 * np.pi * rng.random()
    return middle + radius * (np.cos(angle) * u + np.sin(angle) * v)


def telomere_pair(n, bead_nm, room, rng):
    """Two points on the sphere of radius room, about sqrt(n - 1) bead_nm
    apart: the mean distance between the ends of a random chain of n beads
    (an ideal chain), so the chain starts neither stretched nor folded up.
    """
    chord = min(np.sqrt(n - 1) * bead_nm, 2 * room)
    first = room * random_direction(rng)
    # The second one at the angle that gives this chord, any way around
    angle = 2 * np.arcsin(chord / (2 * room))
    u, v = two_normals(first / room, rng)
    turn = 2 * np.pi * rng.random()
    side = np.cos(turn) * u + np.sin(turn) * v
    last = room * (np.cos(angle) * first / room + np.sin(angle) * side)
    return first, last


def on_cap(room, rng):
    """A point on the sphere of radius room, within BOUQUET_ANGLE of the top
    (+z), with the same chance anywhere on the cap."""
    # cos(tilt) even between cos(BOUQUET_ANGLE) and 1: even on the cap
    cos_tilt = 1 - rng.random() * (1 - np.cos(BOUQUET_ANGLE))
    tilt = np.arccos(cos_tilt)
    turn = 2 * np.pi * rng.random()
    return room * np.array([np.sin(tilt) * np.cos(turn),
                            np.sin(tilt) * np.sin(turn), cos_tilt])


def walk_start(n, bead_nm, room, placed, rng):
    first, last = telomere_pair(n, bead_nm, room, rng)
    return walk(first, last, n, bead_nm, room, placed, rng)


def bouquet(n, bead_nm, room, placed, rng):
    first, last = on_cap(room, rng), on_cap(room, rng)
    apart = np.linalg.norm(last - first)
    if not MIN_GAP * bead_nm <= apart <= (n - 1.1) * bead_nm:
        return None                 # overlapping, or too far for this chain
    return walk(first, last, n, bead_nm, room, placed, rng)


def circular(n, bead_nm, room, placed, rng):
    """A ring of n beads, n chords of length bead_nm."""
    radius = bead_nm / (2 * np.sin(np.pi / n))
    if radius > room:
        raise ValueError(f"a ring of {n} beads does not fit in the nucleus")
    center = random_point(rng, room - radius)
    u, v = two_normals(random_direction(rng), rng)
    angle = 2 * np.pi * np.arange(n) / n
    return center + radius * (np.cos(angle)[:, None] * u
                              + np.sin(angle)[:, None] * v)


SHAPES = {"walk": walk_start, "circular": circular, "bouquet": bouquet}


def make_start(config, rng):
    """(n_beads, 3) positions in nm, in the bead order of chains.py."""
    bead_nm = config["units"]["b"]
    # A bead center stays half a bead inside the envelope
    room = config["nucleus"]["R"] - bead_nm / 2
    shape = SHAPES[config["start"]["shape"]]

    placed = np.empty((0, 3))
    for n in config["chromosomes"]["n_beads"]:
        for _homolog in range(2):
            for _try in range(MAX_TRIES):
                chromosome = shape(n, bead_nm, room, placed, rng)
                if chromosome is None:
                    continue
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
