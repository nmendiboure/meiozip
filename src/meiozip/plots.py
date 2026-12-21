"""Figures of a folder of cells (the output of `meiozip batch`).

Seven figures, one question each:
- pairing: how fast do homologs pair and synapse? (all cells)
- first_link: when does each chromosome pair get its first SC link?
- distance_map: where along the chromosomes do they pair? (one cell)
- tension_map: where along the axes is the tension? (one cell)
- tension_profile: how far does the tension spread from an SC link?
- msd: how mobile are the loci and the telomeres? (all cells)
- polymer: are bond lengths and angles as the physics expects?

Each measure_* function reads one cell; each plot_* function draws one
figure. Lengths are shown in um, times in min. Bands around the means of
tension_profile and first_link: 95 % confidence interval, one cell = one
measure (the frames of a cell are alike: they do not count as many).
"""

from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import t as student

from meiozip.chains import AXIS
from meiozip.forces import fene, wca
from meiozip.zipper import PIONEER

PAIRED_NM = 200   # two homologous loci closer than this look paired
                  # (one spot in Lee et al., 2012, PLoS Genet)

# Colors that stay distinct for color-blind readers
BLUE = "#2F5D8C"
RED = "#C8553D"
GOLD = "#E0A030"
GREY = "#8A8A8A"
INK = "#262626"

STYLE = {
    "font.family": "Carlito",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,   # text stays editable in Illustrator / Inkscape
}

FORMATS = ("pdf", "png")
WIDTH = 3.4   # inches: one column of a journal page


# ---------------------------------------------------------------- reading

def cell_files(folder):
    return sorted(Path(folder).glob("cell_*.h5"))


def config_of(file):
    return yaml.safe_load(file.attrs["config"])


def homolog_distance(file):
    """(frames, SC pairs) distance between facing beads, in nm."""
    x = file["positions"][:]
    a, b = file["sc_pairs"][:].T
    return np.linalg.norm(x[:, a] - x[:, b], axis=2)


# -------------------------------------------------------------- measures

def measure_pairing(file):
    """Share of loci paired (< PAIRED_NM) and of SC pairs closed, per frame."""
    paired = (homolog_distance(file) < PAIRED_NM).mean(axis=1)
    closed = file["sc_closed"][:].mean(axis=1)
    return file["time_s"][:], paired, closed


def measure_first_link(file):
    """Time (s) of the first SC link of each chromosome pair, inf if none."""
    step, sc_pair, code = file["events"][:].T
    pair_of = file["pair"][:][file["sc_pairs"][:, 0]]
    pioneer = code == PIONEER
    first = np.full(pair_of.max() + 1, np.inf)
    np.minimum.at(first, pair_of[sc_pair[pioneer]],
                  step[pioneer] * file.attrs["dt_s"])
    return first


def measure_msd(file, lags):
    """MSD (nm^2) at each lag (in frames), for inner loci and telomeres.

    MSD(lag) = mean of |x(t + lag) - x(t)|^2 over all times t
    Inner loci: axis beads; telomeres: the ones on the envelope.
    """
    x = file["positions"][:]
    inner = np.flatnonzero(file["bead_type"][:] == AXIS)
    telomeres = file["tethered"][:]   # bead numbers already
    msd = {"inner": [], "telomeres": []}
    for lag in lags:
        step2 = ((x[lag:] - x[:-lag]) ** 2).sum(axis=2)
        msd["inner"].append(step2[:, inner].mean())
        msd["telomeres"].append(step2[:, telomeres].mean()
                                if len(telomeres) else np.nan)
    return {name: np.array(values) for name, values in msd.items()}


def link_distance_of_bonds(file):
    """(frames, bonds) distance in beads from each axis bond to the nearest
    closed SC pair of its own chromosome pair; inf if there is none."""
    bonds = file["bonds"][:]
    pair = file["pair"][:]
    position = file["position"][:].astype(float)
    closed = file["sc_closed"][:]
    sc_pairs = file["sc_pairs"][:]
    sc_pair_of = pair[sc_pairs[:, 0]]
    sc_position = position[sc_pairs[:, 0]]
    circular = bool(file.attrs["circular"])

    # Middle of each bond, in beads along the chromosome. A bond is always
    # b -- b+1 (or last -- first for a ring), so its middle is b + 0.5
    i = bonds[:, 0]
    middle = position[i] + 0.5
    length = np.bincount(pair)[pair[i]] / 2   # beads in one homolog

    out = np.full(closed.shape[:1] + middle.shape, np.inf)
    for p in np.unique(pair):
        on_p = pair[i] == p
        sc_p = sc_pair_of == p
        gap = np.abs(middle[on_p][:, None] - sc_position[sc_p][None, :])
        if circular:
            gap = np.minimum(gap, length[on_p][:, None] - gap)
        # inf where the SC pair is open, then the nearest closed one
        gaps = np.where(closed[:, None, sc_p], gap[None], np.inf)
        out[:, on_p] = gaps.min(axis=2)
    return out


def measure_tension_profile(file, max_beads):
    """Sum and count of the axis tension (pN) by distance to the nearest SC
    link: bins of 1 bead from 0.5 to max_beads. Also the tension of the
    frames with no link at all, for comparison."""
    tension = file["tension"][:]
    distance = link_distance_of_bonds(file)
    no_link = ~file["sc_closed"][:].any(axis=1)
    bins = np.floor(distance).astype(float)   # 0.5 -> 0, 1.5 -> 1 ...
    keep = bins < max_beads
    sums = np.bincount(bins[keep].astype(int), tension[keep],
                       minlength=max_beads)
    counts = np.bincount(bins[keep].astype(int), minlength=max_beads)
    return sums, counts, tension[no_link].ravel()


def measure_polymer(file, every=10):
    """Bond lengths (nm) and bending angles (degrees, 0 = straight), from
    one frame in `every` (nearby frames are alike)."""
    x = file["positions"][::every]
    i, j = file["bonds"][:].T
    lengths = np.linalg.norm(x[:, j] - x[:, i], axis=2).ravel()
    a, b, c = file["angles"][:].T
    u = x[:, b] - x[:, a]
    v = x[:, c] - x[:, b]
    cos = (u * v).sum(axis=2) / (np.linalg.norm(u, axis=2)
                                 * np.linalg.norm(v, axis=2))
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1))).ravel()
    return lengths, angles


# ---------------------------------------------------------------- figures

def label_end(ax, x, y, text, color):
    """Write a curve's name at its right end: no legend box."""
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0),
                textcoords="offset points", va="center", color=color,
                fontweight="bold")


def mean_ci(rows):
    """Mean of the cells and half-width of its 95 % confidence interval.

    rows (cells, points): one value per cell; nan = no value in this cell.
    half-width = t s / sqrt(n)
    (n: cells with a value; s: standard deviation between them; t: Student
    factor for 95 %, 2.0 for many cells, larger for few). nan if n < 2.
    """
    rows = np.asarray(rows, float)
    n = np.isfinite(rows).sum(axis=0)
    mean = np.full(rows.shape[1], np.nan)
    half = mean.copy()
    some, many = n > 0, n > 1
    mean[some] = np.nanmean(rows[:, some], axis=0)
    half[many] = (student.ppf(0.975, n[many] - 1) / np.sqrt(n[many])
                  * np.nanstd(rows[:, many], axis=0, ddof=1))
    return mean, half


def smooth(values, window):
    """Running mean over `window` frames, along the last axis."""
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    return np.apply_along_axis(np.convolve, -1, values, kernel, "valid")


def plot_pairing(files, window_s=30):
    """% of loci paired and % of SC closed against time, mean of the cells
    and the spread between cells (25 to 75 %), smoothed over window_s."""
    rows = [measure_pairing(file) for file in files]
    time_s = rows[0][0]
    frame_s = time_s[1] - time_s[0]
    window = min(len(time_s), max(1, round(window_s / frame_s)))
    time_min = smooth(time_s, window) / 60
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    for k, name, color in ((1, "paired", BLUE), (2, "synapsed", RED)):
        values = smooth(100 * np.array([row[k] for row in rows]), window)
        low, high = np.percentile(values, [25, 75], axis=0)
        ax.fill_between(time_min, low, high, color=color, alpha=0.18, lw=0)
        mean = values.mean(axis=0)
        ax.plot(time_min, mean, color=color)
        label_end(ax, time_min, mean, name, color)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Homologous loci (%)")
    ax.set_xlim(0, time_s[-1] / 60)
    ax.set_ylim(0, None)
    cells = (f"cell {files[0].attrs['seed']}" if len(files) == 1
             else f"{len(files)} cells")
    ax.set_title(f"Pairing and synapsis  ·  {cells}")
    return fig


def plot_first_link(files):
    """% of chromosome pairs that already had a first SC link, against time.
    Band: 95 % confidence interval of the mean of the cells."""
    end_s = files[0]["time_s"][-1]
    first = [measure_first_link(file) for file in files]
    time_s = np.linspace(0, end_s, 500)
    # One row per cell: the % of its pairs linked before each time
    rows = [100 * (cell[:, None] <= time_s).mean(axis=0) for cell in first]
    mean, half = mean_ci(rows)
    linked = np.concatenate(first) <= end_s
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    ax.fill_between(time_s / 60, np.clip(mean - half, 0, 100),
                    np.clip(mean + half, 0, 100), color=RED, alpha=0.18, lw=0)
    ax.plot(time_s / 60, mean, color=RED)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Pairs with a first link (%)")
    ax.set_xlim(0, end_s / 60)
    ax.set_ylim(0, 100)
    ax.set_title(f"First SC link  ·  {linked.sum()} of {len(linked)} pairs")
    return fig


def per_pair_rows(file):
    """For each chromosome pair: (pair, slice of its SC pairs)."""
    sc_pair_of = file["pair"][:][file["sc_pairs"][:, 0]]
    return [(p, np.flatnonzero(sc_pair_of == p))
            for p in np.unique(sc_pair_of)]


def stacked_axes(file, n_columns_per_pair=1):
    """One row of panels per chromosome pair, height = its length."""
    rows = per_pair_rows(file)
    heights = [len(sc) * n_columns_per_pair for _, sc in rows]
    fig, axes = plt.subplots(
        len(rows), 1, figsize=(WIDTH + 0.6, 0.6 + 0.035 * sum(heights)),
        sharex=True, gridspec_kw={"height_ratios": heights, "hspace": 0.15})
    return fig, np.atleast_1d(axes), rows


def time_bins(time_s, n_columns=300):
    """Average neighbouring frames so a map has ~n_columns columns."""
    group = max(1, len(time_s) // n_columns)
    n = len(time_s) // group * group
    return group, n


def average_frames(values, group, n):
    return values[:n].reshape(n // group, group, -1).mean(axis=1)


def plot_distance_map(file):
    """Distance between homologous loci, chromosome position x time.
    Yellow = paired; the white ticks on the left mark the DSBs."""
    time_s = file["time_s"][:]
    group, n = time_bins(time_s)
    distance = average_frames(homolog_distance(file), group, n) / 1000
    dsb = file["sc_dsb"][:]
    extent_x = (0, time_s[n - 1] / 60)
    fig, axes, rows = stacked_axes(file)
    for ax, (p, sc) in zip(axes, rows):
        image = ax.imshow(distance[:, sc].T, aspect="auto", origin="lower",
                          cmap="viridis_r", vmin=0, vmax=1,
                          interpolation="none",
                          extent=(*extent_x, -0.5, len(sc) - 0.5))
        for bead in np.flatnonzero(dsb[sc]):
            ax.plot(-0.012, bead, marker=">", color=RED, ms=4, clip_on=False,
                    transform=ax.get_yaxis_transform())
        ax.set_ylabel(f"chr {p + 1}", rotation=0, ha="right", va="center",
                      labelpad=10)
        ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(axis="x", length=0 if ax is not axes[-1] else 3)
    axes[-1].spines["bottom"].set_visible(True)
    axes[-1].set_xlabel("Time (min)")
    axes[0].set_title(f"Homolog distance  ·  cell {file.attrs['seed']}")
    bar = fig.colorbar(image, ax=axes, shrink=0.6, aspect=15, pad=0.03)
    bar.set_label("Distance (µm)")
    bar.outline.set_visible(False)
    return fig


def plot_tension_map(file):
    """Axis tension, bond x time, both homologs of each pair (A above B).
    Darker = more stretched."""
    time_s = file["time_s"][:]
    group, n = time_bins(time_s)
    tension = average_frames(file["tension"][:], group, n)
    chain_of = file["chain"][:][file["bonds"][:, 0]]
    limit = np.percentile(tension, 99)
    extent_x = (0, time_s[n - 1] / 60)
    fig, axes, rows = stacked_axes(file, n_columns_per_pair=2)
    for ax, (p, _) in zip(axes, rows):
        a, b = 2 * p, 2 * p + 1
        block = np.vstack([tension[:, chain_of == b].T,
                           tension[:, chain_of == a].T])
        image = ax.imshow(block, aspect="auto", origin="lower", cmap="Reds",
                          vmin=0, vmax=limit, interpolation="none",
                          extent=(*extent_x, 0, len(block)))
        ax.axhline(len(block) / 2, color="white", lw=1.2)
        ax.set_ylabel(f"chr {p + 1}", rotation=0, ha="right", va="center")
        ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(axis="x", length=0 if ax is not axes[-1] else 3)
    axes[-1].spines["bottom"].set_visible(True)
    axes[-1].set_xlabel("Time (min)")
    axes[0].set_title(f"Axis tension  ·  cell {file.attrs['seed']}")
    bar = fig.colorbar(image, ax=axes, shrink=0.6, aspect=15, pad=0.03)
    bar.set_label("Tension (pN)")
    bar.outline.set_visible(False)
    return fig


def plot_tension_profile(files, max_beads=15):
    """Mean axis tension against the distance to the nearest SC link.

    One profile per cell, then their mean. Band: 95 % confidence interval.
    With several cells, distances seen in one cell only are left out.
    Dashed line: the tension when there is no link.
    """
    profiles, free = [], []
    for file in files:
        sums, counts, no_link = measure_tension_profile(file, max_beads)
        profiles.append(np.divide(sums, counts, where=counts > 0,
                                  out=np.full(max_beads, np.nan)))
        if no_link.size:
            free.append(no_link.mean())
        bead_nm = file.attrs["bead_nm"]
    mean, half = mean_ci(profiles)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    if free:
        ax.axhline(np.mean(free), color=GREY, lw=1, ls=(0, (4, 3)))
        ax.annotate("no link", (1, np.mean(free)), xycoords=("axes fraction",
                    "data"), xytext=(0, 4), textcoords="offset points",
                    ha="right", color=GREY)
    has = np.isfinite(profiles).sum(axis=0) >= min(2, len(files))
    distance_um = (np.arange(max_beads) + 0.5) * bead_nm / 1000
    if has.any():
        x, y, h = distance_um[has], mean[has], half[has]
        ax.fill_between(x, y - h, y + h, color=RED, alpha=0.18, lw=0)
        ax.plot(x, y, color=RED, marker="o", ms=3.5)
    ax.set_xlabel("Distance to the nearest SC link (µm)")
    ax.set_ylabel("Axis tension (pN)")
    ax.set_xlim(0, None)
    ax.set_title("Tension spread from the SC")
    return fig


def plot_msd(files):
    """MSD against lag time, log-log, for inner loci and telomeres."""
    time_s = files[0]["time_s"][:]
    frame_s = time_s[1] - time_s[0]
    longest = max(1, len(time_s) // 4)   # longer lags have too few samples
    lags = np.unique(np.geomspace(1, longest, 30).astype(int))
    rows = [measure_msd(file, lags) for file in files]
    lag_s = lags * frame_s
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    for name, label, color in (("inner", "loci", BLUE),
                               ("telomeres", "telomeres", GOLD)):
        msd = np.nanmean([row[name] for row in rows], axis=0) / 1e6
        if np.isnan(msd).all():
            continue
        ax.plot(lag_s, msd, color=color)
        label_end(ax, lag_s, msd, label, color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Lag time (s)")
    ax.set_ylabel("MSD (µm²)")
    ax.set_title("Mobility")
    return fig


def plot_polymer(files):
    """Histograms of bond lengths and bending angles. Dashed: a free chain,
    with no tension (the tethered chains here are a bit stretched)."""
    lengths, angles = [], []
    for file in files:
        l, a = measure_polymer(file)
        lengths.append(l)
        angles.append(a)
    lengths = np.concatenate(lengths)
    angles = np.concatenate(angles)
    config = config_of(files[0])
    bead_nm = config["units"]["b"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH + 0.6, 2.1))
    fig.subplots_adjust(wspace=0.35)

    # Bond: P(l) ~ l^2 exp(-E(l) / kT), E = FENE + WCA (see forces.py)
    # (l: bond length, sigma; E in kT)
    k, lmax = config["axis"]["k"], config["axis"]["lmax"]
    l = np.linspace(max(lengths.min() / bead_nm, 0.8),
                    min(lengths.max() / bead_nm, 0.999 * lmax), 300)
    energy = np.array([fene(d, k, lmax)[0] + wca(d)[0] for d in l])
    expected = l ** 2 * np.exp(-(energy - energy.min()))
    l = l * bead_nm
    expected /= np.trapezoid(expected, l)
    left.hist(lengths, bins=60, density=True, color=BLUE, alpha=0.75, lw=0)
    left.plot(l, expected, color=INK, lw=0.9, ls=(0, (3, 2)))
    left.set_xlabel("Bond length (nm)")
    left.set_ylabel("Density")
    left.set_yticks([])

    # Bending: P(theta) ~ sin(theta) exp(-kappa (1 - cos theta) / kT)
    # (kappa in kT)
    kappa = config["axis"]["kappa"]
    theta = np.linspace(0, 180, 300)
    rad = np.radians(theta)
    expected = np.sin(rad) * np.exp(-kappa * (1 - np.cos(rad)))
    expected /= np.trapezoid(expected, theta)
    right.hist(angles, bins=np.arange(0, 181, 5), density=True, color=GOLD,
               alpha=0.85, lw=0)
    right.plot(theta, expected, color=INK, lw=0.9, ls=(0, (3, 2)))
    at = np.searchsorted(theta, 100)
    right.annotate("free chain", (theta[at], expected[at]), xytext=(5, 3),
                   textcoords="offset points", color=INK)
    right.set_xlabel("Bending angle (°)")
    right.set_xlim(0, 180)
    right.set_xticks([0, 45, 90, 135, 180])
    right.set_yticks([])
    left.set_title("Polymer")
    return fig


# ------------------------------------------------------------------ all

def draw_all(paths, map_path, out, fmt):
    """The seven figures of the cells in paths, written into out. Maps show
    the cell map_path. fmt: one of FORMATS. Return the files written."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with mpl.rc_context(STYLE):
        files = [h5py.File(path) for path in paths]
        try:
            with h5py.File(map_path) as map_file:
                figures = {
                    "pairing": plot_pairing(files),
                    "first_link": plot_first_link(files),
                    "distance_map": plot_distance_map(map_file),
                    "tension_map": plot_tension_map(map_file),
                    "tension_profile": plot_tension_profile(files),
                    "msd": plot_msd(files),
                    "polymer": plot_polymer(files),
                }
        finally:
            for file in files:
                file.close()
        for name, fig in figures.items():
            path = out / f"{name}.{fmt}"
            fig.savefig(path)
            written.append(path)
            plt.close(fig)
    return written


def plot_cell(path, fmt="pdf"):
    """The figures of one cell only, into plots/<cell>/ next to its file."""
    return draw_all([path], path, path.parent / "plots" / path.stem, fmt)


def plot_folder(folder, seed=None, fmt="pdf"):
    """The figures of all the cells of a folder, into folder/plots/. Maps
    show cell `seed` (default: the first cell). Return the files written."""
    paths = cell_files(folder)
    if not paths:
        raise ValueError(f"no cell_*.h5 in {folder}")
    if seed is not None:
        map_path = Path(folder) / f"cell_{seed:04d}.h5"
        if not map_path.exists():
            raise ValueError(f"no {map_path}")
    else:
        map_path = paths[0]
    return draw_all(paths, map_path, Path(folder) / "plots", fmt)
