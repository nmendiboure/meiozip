"""Draw the small schemas of the docs into img/*.svg.
Run from the repository root: python img/schemas.py

Lengths are in beads: 1 = b = 100 nm. Beads are drawn smaller than
they are, so that the bonds show, except where their size matters.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch

OUT = "img"
ORANGE, BLUE, INK, GREY, RED, LIGHT = (
    "#f47230", "#257de0", "#191919", "#9c9c9c", "#ec4647", "#d6d6d6")
# Text is drawn as shapes: it looks the same without Carlito installed.
# DejaVu Sans is for the few signs that Carlito does not have.
plt.rcParams.update({"font.size": 10.5, "svg.fonttype": "path",
                     "font.family": ["Carlito", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Carlito",
                     "mathtext.it": "Carlito:italic", "text.color": INK})
R_DRAWN = 0.17   # radius of a drawn bead


def panel(ax, xlim, ylim, title=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10.5)


def bead(ax, p, color=INK, r=R_DRAWN, face=None, z=3, lw=1.5, alpha=1):
    ax.add_patch(Circle(p, r, fc=face or color, ec=color, lw=lw, zorder=z,
                        alpha=alpha))


def line(ax, p, q, color=INK, lw=2, ls="-", z=1, alpha=1):
    ax.plot(*np.array([p, q]).T, ls, color=color, lw=lw, zorder=z,
            alpha=alpha, solid_capstyle="round")


def spring(ax, p, q, color=INK, coils=5, amp=0.09, lw=1.4, z=1):
    """A zigzag from p to q, straight at both ends."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    u = q - p
    length = np.hypot(*u)
    u = u / length
    n = np.array([-u[1], u[0]])
    t = np.linspace(0.2, 0.8, 2 * coils + 1)
    side = np.where(np.arange(len(t)) % 2 == 0, 0, 1)
    side[1::2] = np.where(np.arange(1, len(t), 2) % 4 == 1, 1, -1)
    pts = [p] + [p + ti * length * u + s * amp * n
                 for ti, s in zip(t, side)] + [q]
    ax.plot(*np.array(pts).T, color=color, lw=lw, zorder=z)


def arrow(ax, p, q, color=ORANGE, lw=1.4, rad=0.0, ls="-", z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10,
                                 color=color, lw=lw, ls=ls, shrinkA=0,
                                 shrinkB=0, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}"))


def note(ax, text, xy=(0.5, -0.04), size=9.5, color=INK):
    ax.text(*xy, text, transform=ax.transAxes, ha="center", va="top",
            fontsize=size, color=color)


def dsb(ax, p):
    ax.plot(*p, marker=(4, 1, 45), ms=11, color=RED, zorder=5)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# 1. One Brownian step
fig, ax = plt.subplots(figsize=(3.6, 2.3))
panel(ax, (-0.4, 3.3), (-0.55, 1.45), "One Brownian step")
start, drift, end = np.array([0, 0]), np.array([1.6, 0]), np.array([2.4, 0.9])
bead(ax, start, GREY, face="white")
arrow(ax, start + [0.2, 0], drift, BLUE, lw=1.8)
arrow(ax, drift, end - [0.13, 0.15], ORANGE, lw=1.6, ls="--")
bead(ax, end, INK)
ax.text(0.8, -0.18, "drift  (D / kT) F Δt", color=BLUE,
        ha="center", va="top", fontsize=10.5)
ax.text(2.15, 0.35, "random kick\n√(2 D Δt) ξ",
        color=ORANGE, ha="left", va="center", fontsize=10)
ax.text(0, 0.3, "before", ha="center", fontsize=9, color=GREY)
ax.text(2.4, 1.2, "after", ha="center", fontsize=9)
save(fig, "brownian")


# 2. The axis: bond, bending, excluded volume
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.1))
ax = axes[0]
panel(ax, (-0.4, 1.6), (-0.7, 0.6), "Bond")
p, q = np.array([0, 0]), np.array([1.25, 0])
spring(ax, p, q)
bead(ax, p)
bead(ax, q)
ax.annotate("", (0, -0.35), (1.25, -0.35),
            arrowprops=dict(arrowstyle="<->", color=GREY, lw=1))
ax.text(0.62, -0.42, "l", ha="center", va="top", style="italic")
note(ax, "FENE bond, never longer than lmax = 130 nm\nrest length 95 nm, tension T")

ax = axes[1]
panel(ax, (-0.3, 2.1), (-0.7, 1.0), "Bending")
a, b0 = np.array([0, 0]), np.array([1, 0])
angle = np.radians(35)
c = b0 + [np.cos(angle), np.sin(angle)]
line(ax, a, b0)
line(ax, b0, c)
line(ax, b0, b0 + [0.75, 0], GREY, lw=1, ls="--")
ax.add_patch(Arc(b0, 0.9, 0.9, theta1=0, theta2=35, color=ORANGE, lw=1.5))
ax.text(1.5, 0.12, "θ", color=ORANGE, fontsize=11)
for p in (a, b0, c):
    bead(ax, p)
note(ax, "a bend costs κ (1 − cos θ)\nθ = 0 when straight")

ax = axes[2]
panel(ax, (-0.7, 1.5), (-0.75, 0.75), "Excluded volume")
p, q = np.array([0, 0]), np.array([0.8, 0])
for x in (p, q):
    ax.add_patch(Circle(x, 0.5, fc=BLUE, ec=BLUE, alpha=0.15, lw=1.2))
    bead(ax, x, BLUE, r=0.05)
arrow(ax, p, p - [0.45, 0], BLUE)
arrow(ax, q, q + [0.45, 0], BLUE)
note(ax, "closer than 112 nm: pushed apart\nWCA, hard beads (1 kT at contact)")
save(fig, "axis")


# 3. Nucleus: wall, telomeres, RTM
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
theta = np.radians(np.linspace(40, 140, 200))
envelope = np.c_[np.cos(theta), np.sin(theta)] * 4


def draw_envelope(ax):
    ax.plot(*envelope.T, color=LIGHT, lw=6, solid_capstyle="round",
            zorder=0)


ax = axes[0]
panel(ax, (-2.9, 2.9), (1.2, 4.4), "Envelope and telomeres")
draw_envelope(ax)
tel = 4 * np.array([np.cos(np.radians(105)), np.sin(np.radians(105))])
chain = [tel + [0.25 * k, -0.8 * k] for k in range(1, 4)]
for p, q in zip([tel] + chain[:-1], chain):
    line(ax, p, q)
for p in chain:
    bead(ax, p)
bead(ax, tel, ORANGE)
ax.text(*(tel + [-0.35, 0.05]), "telomere", ha="right", va="center",
        fontsize=9.5, color=ORANGE)
out = 4.35 * np.array([np.cos(np.radians(65)), np.sin(np.radians(65))])
bead(ax, out, INK)
arrow(ax, out, out * 0.86, BLUE)
ax.text(*(out + [0.25, 0]), "outside:\npushed back", fontsize=9.5,
        va="center", color=BLUE)
note(ax, "telomeres are held on the envelope\nbut can slide along it")

ax = axes[1]
panel(ax, (-2.9, 2.9), (1.2, 4.4), "RTM kick")
draw_envelope(ax)
for k, deg in enumerate((115, 105, 95)):
    p = 4 * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    bead(ax, p, ORANGE, face=ORANGE if k == 2 else "white",
         alpha=1 if k == 2 else 0.6)
arc = Arc((0, 0), 7.4, 7.4, theta1=80, theta2=118, color=ORANGE, lw=1.5)
ax.add_patch(arc)
tip = 3.7 * np.array([np.cos(np.radians(80)), np.sin(np.radians(80))])
arrow(ax, tip + [-0.12, -0.02], tip + [0.02, -0.05], ORANGE)
ax.text(0, 2.9, "force F along the envelope, for t s", ha="center",
        fontsize=9.5, color=ORANGE)
note(ax, "each telomere starts a kick\nkon times per second")
save(fig, "nucleus")


# 4. The SC zipper
def homologs(ax, n, gaps=None):
    """Homolog A at y = 1, B at y = 0. Returns their positions."""
    gaps = gaps or {}
    a = np.array([[k, 1.0] for k in range(n)])
    b = np.array([[k, 1.0 - gaps.get(k, 1.0)] for k in range(n)])
    for x in (a, b):
        for k in range(n - 1):
            line(ax, x[k], x[k + 1], z=1)
    return a, b


def links(ax, a, b, closed, color=ORANGE):
    for k in closed:
        spring(ax, a[k], b[k], color, coils=3, amp=0.08, lw=1.3)


def beads(ax, a, b):
    for x in (a, b):
        for p in x:
            bead(ax, p)


fig, axes = plt.subplots(1, 4, figsize=(10, 2.3))
n = 5
xl, yl = (-0.5, n - 0.5), (-1.0, 1.5)

ax = axes[0]
panel(ax, xl, yl, "Pioneer link")
a, b = homologs(ax, n)
beads(ax, a, b)
dsb(ax, a[2])
arrow(ax, a[2] + [0.28, -0.15], b[2] + [0.28, 0.15], ORANGE, rad=-0.4)
note(ax, "at a DSB, if d < d1\nrate kon1")

ax = axes[1]
panel(ax, xl, yl, "Zippering")
a, b = homologs(ax, n)
links(ax, a, b, [2])
beads(ax, a, b)
dsb(ax, a[2])
arrow(ax, a[3] + [0.28, -0.15], b[3] + [0.28, 0.15], ORANGE, rad=-0.4)
note(ax, "next to a closed pair, if d < d2\nrate kon2")

ax = axes[2]
panel(ax, xl, yl, "Unzipping")
a, b = homologs(ax, n)
links(ax, a, b, [1, 2, 3])
beads(ax, a, b)
ax.plot(3.32, 0.5, marker=r"$\times$", ms=8, color=ORANGE, zorder=5)
note(ax, "an end opens at koff1,\nthe inside at koff2 (≈ 0)")

ax = axes[3]
panel(ax, xl, yl, "Bell law")
a, b = homologs(ax, n, gaps={2: 1.45})
links(ax, a, b, [2])
beads(ax, a, b)
arrow(ax, b[2] + [0, -0.05], b[2] + [0, -0.45], BLUE)
arrow(ax, a[2] + [0, 0.05], a[2] + [0, 0.45], BLUE)
note(ax, "a stretched link opens faster\nkoff × exp(T xbell_off / kT)")
save(fig, "zipper")


# 5. Seat belt: tension around a link holds back other links
fig, ax = plt.subplots(figsize=(6.4, 2.2))
n = 11
panel(ax, (-0.5, n - 0.5), (-0.7, 1.5),
      "Seat belt: the tension around a link holds back new links nearby")
a = np.array([[k, 1.0] for k in range(n)])
b = np.array([[k, 0.0] for k in range(n)])
cmap = plt.get_cmap("Reds")
for x in (a, b):
    for k in range(n - 1):
        distance = abs(k + 0.5 - 2.5)
        color = cmap(0.85 * np.exp(-distance / 2.5) + 0.12)
        line(ax, x[k], x[k + 1], color, lw=3)
links(ax, a, b, [2, 3])
beads(ax, a, b)
dsb(ax, a[3])
for k, ok in ((5, False), (9, True)):
    dsb(ax, a[k])
    ax.text(k, 1.35, "slowed" if not ok else "free", ha="center",
            fontsize=9.5, color=RED if not ok else GREY)
ax.text(2.5, -0.45, "first link", ha="center", fontsize=9.5, color=ORANGE)
note(ax, "red: axis tension. With interference on, each DSB has\n"
     "kon1 × exp(−T xbell_on / kT), T = axis tension around it", xy=(0.5, -0.08))
save(fig, "seat_belt")


# 6. Topo II: a gate lets one bead pass through another
fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
R_TRUE = 0.5   # beads at their real size here: the overlap is the point
steps = (("Contact", 1.1, False, "closer than 112 nm\nWCA on"),
         ("Gate opens", 0.2, True, "rate topo.kon\nWCA off for this pair"),
         ("Passes through", -1.05, True, "the gate stays open\nwhile they touch"),
         ("Gate closes", -1.3, False, "112 nm apart or more\nWCA back on"))
for ax, (title, y, gate, text) in zip(axes, steps):
    panel(ax, (-1.6, 1.6), (-2.0, 2.1), title)
    for x in (-1.0, 0.0, 1.0):          # axis B, across
        bead(ax, (x, 0), INK, r=R_TRUE, face=LIGHT, z=2, lw=1)
    line(ax, (-1.6, 0), (1.6, 0), INK, lw=2, z=1)
    line(ax, (0, 2.1), (0, y), BLUE, lw=2, z=1)   # axis A, from above
    bead(ax, (0, y), BLUE, r=R_TRUE, face=BLUE, z=4, lw=1,
         alpha=0.55 if gate else 0.9)
    if gate:                            # the two beads of the gate
        for centre in ((0, 0), (0, y)):
            ax.add_patch(Circle(centre, R_TRUE + 0.06, fc="none", ec=ORANGE,
                                lw=1.6, ls="--", zorder=5))
    note(ax, text)
save(fig, "topo")
