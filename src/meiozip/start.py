"""Start positions of the beads, in nm, nucleus center at (0, 0, 0).

Every bond is one bead long (bead_nm) and no two beads overlap. Homologs
are placed independently: pairing is what we simulate.
"""

import numpy as np

BOUQUET_ANGLE = 0.5   # telomeres within this angle of the top, rad (30 deg)
MIN_GAP = 0.9         # two beads at least this x bead_nm apart
MAX_TRIES = 1000      # chromosomes tried before giving up
STEP_TRIES = 50       # directions tried for each bead of a walk


###############################################################################
# Random points and directions
###############################################################################

def random_direction(rng):
    """A unit vector, any direction with the same chance."""
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def random_point(rng, radius):
    """A point anywhere in a ball, with the same chance."""
    # The cube root keeps the density even: there is more room far out
    return random_direction(rng) * radius * rng.random() ** (1 / 3)


def two_normals(direction, rng):
    """Two unit vectors at right angles to direction and to each other."""
    u = np.cross(direction, random_direction(rng))
    u /= np.linalg.norm(u)
    return u, np.cross(direction, u)


def on_circle(a, b, bead_nm, rng):
    """A point one bead_nm from both a and b, anywhere around them."""
    middle = (a + b) / 2
    half = np.linalg.norm(b - a) / 2
    radius = np.sqrt(max(bead_nm ** 2 - half ** 2, 0.0))
    u, v = two_normals((b - a) / (2 * half), rng)
    angle = 2 * np.pi * rng.random()
    return middle + radius * (np.cos(angle) * u + np.sin(angle) * v)


def on_cap(room, rng):
    """A point in the bouquet: on the sphere of radius room, near the top."""
    # Even cos(tilt), so that the points are even on the cap
    cos_tilt = 1 - rng.random() * (1 - np.cos(BOUQUET_ANGLE))
    tilt = np.arccos(cos_tilt)
    turn = 2 * np.pi * rng.random()
    return room * np.array([np.sin(tilt) * np.cos(turn),
                            np.sin(tilt) * np.sin(turn), cos_tilt])


###############################################################################
# Random walk between two telomeres
###############################################################################

def is_free(point, beads, gap):
    """True if point is at least gap from every bead."""
    if len(beads) == 0:
        return True
    return np.linalg.norm(beads - point, axis=1).min() >= gap


def walk(first, last, n, bead_nm, room, placed, rng):
    """n beads from telomere first to telomere last.

    Returns None if the walk gets stuck.
    """
    gap = MIN_GAP * bead_nm
    beads = [first]
    for k in range(1, n - 1):
        left = n - 1 - k          # bonds from this bead to last
        others = np.vstack([placed, np.reshape(beads[:-1], (-1, 3)), [last]])
        for _ in range(STEP_TRIES):
            if left > 1:
                # One bond further, if last can still be reached from there.
                # 0.1 bond of slack, so that the walk can always end on last
                point = beads[-1] + bead_nm * random_direction(rng)
                reach = np.linalg.norm(point - last) <= (left - 0.1) * bead_nm
            else:
                # Bead before last: one bond from both its neighbours
                point = on_circle(beads[-1], last, bead_nm, rng)
                reach = True
            if (reach and np.linalg.norm(point) <= room
                    and is_free(point, others, gap)):
                beads.append(point)
                break
        else:
            return None
    beads.append(last)
    return np.array(beads)


###############################################################################
# The three start shapes, for one chromosome of n beads
#
# room: radius of the sphere where bead centers may go
# placed: the beads already there
###############################################################################

def telomere_pair(n, bead_nm, room, rng):
    """Two telomeres, as far apart as the ends of a random chain: about
    sqrt(n - 1) bonds. The chain starts neither stretched nor folded up.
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


def walk_start(n, bead_nm, room, placed, rng):
    """Telomeres anywhere on the envelope."""
    first, last = telomere_pair(n, bead_nm, room, rng)
    return walk(first, last, n, bead_nm, room, placed, rng)


def bouquet(n, bead_nm, room, placed, rng):
    """Both telomeres near the top of the envelope."""
    first, last = on_cap(room, rng), on_cap(room, rng)
    apart = np.linalg.norm(last - first)
    if not MIN_GAP * bead_nm <= apart <= (n - 1.1) * bead_nm:
        return None                 # overlapping, or too far for this chain
    return walk(first, last, n, bead_nm, room, placed, rng)


def circular(n, bead_nm, room, placed, rng):
    """A ring, anywhere in the nucleus."""
    radius = bead_nm / (2 * np.sin(np.pi / n))
    if radius > room:
        raise ValueError(f"a ring of {n} beads does not fit in the nucleus")
    center = random_point(rng, room - radius)
    u, v = two_normals(random_direction(rng), rng)
    angle = 2 * np.pi * np.arange(n) / n
    return center + radius * (np.cos(angle)[:, None] * u
                              + np.sin(angle)[:, None] * v)


SHAPES = {"walk": walk_start, "circular": circular, "bouquet": bouquet}


###############################################################################
# All the chromosomes
###############################################################################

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
                # Keep it if it is inside and touches no other chromosome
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
