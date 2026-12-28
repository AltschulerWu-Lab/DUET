"""Fig 2: synthetic benchmark of DUET's surrogate and swap search (180 x 105 mm).

    a  the design problem (schematic pool)
    b  five surrogates against accuracy, one condition        c  Spearman rho, all 240 conditions
    d  fronts recovered by the same swap search with each      e  hypervolume ratio, all 240 conditions
       surrogate, same condition as b

The condition shown in b and d (pool 13, position-varying asymmetric channel, 10% error) was chosen as
an illustration, not by a rule. NLL and Hamming distance rank codebooks differently there. The script
prints where its values fall among the 240 conditions.

Reads conditions.csv and fronts.pkl from the config's outdir, written by benchmark.py. Writes
figures/synthetic_enumeration.svg and .pdf there, plus a .png for viewing, and prints the numbers
quoted in the text.

This is the script that drew the paper's figure (as run 2026-12-27), changed only to take the
folders and the pools from the config file and to pass orientation="horizontal" to boxplot in
place of the deprecated vert=False.

Usage: python make_figure.py --config config.yaml
"""
import pickle

import numpy as np
import pandas as pd

import benchmark as B  # the script's own folder is on sys.path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from duet.plotting import BASELINE_OBJECTIVE_PALETTE, apply_style, save_panel, slot_width_mm  # noqa: E402
import panel_a  # noqa: E402

apply_style()
NAME = {"duet": "DUET", "mean_nll": "Mean NLL", "min_nll": "Minimum NLL", "mean_hamming": "Mean Hamming", "min_hamming": "Minimum Hamming"}
COLOR = {k: BASELINE_OBJECTIVE_PALETTE[c] for k, c in {
    "duet": "duet_objective", "mean_nll": "mean_pairwise_nll", "min_nll": "min_pairwise_nll",
    "mean_hamming": "mean_pairwise_hamming", "min_hamming": "min_pairwise_hamming"}.items()}
TITLE = COLOR | {"mean_hamming": "#B0629A"}  # the light tint is hard to read as text
KEYS = {"rho": [f"rho_{o}" for o in NAME], "hvr": [f"hvr_swap_{o}" for o in NAME], "greedy": [f"hvr_greedy_{o}" for o in NAME]}

OUTDIR, _, POOLS, _ = B.read_config()
d = pd.read_csv(OUTDIR / "conditions.csv")
with open(OUTDIR / "fronts.pkl", "rb") as fh:
    fronts = pickle.load(fh)
TOTAL = len(POOLS) * len(B.CHANNELS) * len(B.RATES)  # 240 with the paper's 20 pools
assert len(d) == len(fronts) == TOTAL and sorted(d.pool.unique()) == sorted(POOLS) and d.notna().all().all()
assert 13 in POOLS, "the example condition of panels b and d is in pool 13"
cols = KEYS["rho"] + KEYS["hvr"]
ex = d[(d.pool == 13) & (d.channel == "position_varying_asymmetric") & (d.error_rate == 0.1)].iloc[0]
print("example:", ex.pool, ex.channel, ex.error_rate, ex[cols].astype(float).round(2).tolist())
print(pd.DataFrame({"value": ex[cols].astype(float), "median": d[cols].median(), "percentile": 100 * d[cols].rank(pct=True).loc[ex.name]}).round(2).to_string())

for key, names in KEYS.items():
    q = d[names]
    print(q.quantile([0, .25, .5, .75, 1]).round(4).to_string())
    print("DUET's surrogate strictly highest in", int((q.iloc[:, 0] > q.iloc[:, 1:].max(axis=1) + 1e-9).sum()), f"of {TOTAL}\n")
others = d[KEYS["hvr"][1:] + KEYS["greedy"][1:]].max(axis=1)
print("DUET (swaps) above greedy selection with its own surrogate in", int((d.hvr_swap_duet > d.hvr_greedy_duet + 1e-9).sum()),
      "and above all eight distance-based alternatives in", int((d.hvr_swap_duet > others + 1e-9).sum()), f"of {TOTAL}")
for by in ("error_rate", "channel"):
    print(d.groupby(by)[sum(KEYS.values(), [])].median().round(2).T.to_string(), "\n")

W, H, ROW, STEP = 180.0, 105.0, 50.0, 55.0  # page, row height, row pitch (mm)
SIDE, MID = slot_width_mm(4), slot_width_mm(4, span=2)
X1, X2 = SIDE + 4.0, SIDE + MID + 8.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))


def add_ax(x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


ov = fig.add_axes([0, 0, 1, 1], zorder=5)
ov.set_xlim(0, W), ov.set_ylim(H, 0), ov.axis("off"), ov.patch.set_alpha(0)
for s, x, y in zip("abcde", [0, X1, X2, X1, X2], [0, 0, 0, STEP, STEP]):
    ov.text(x + 0.3, y + 3.0, s, fontsize=8, fontweight="bold")
panel_a.check()
panel_a.draw(ov)

gap, left, top, height = 8.5, 11.0, 10.0, 30.5
big = min(height, 0.40 * (MID - left))


def boxes(y, gap, between):
    """DUET at full height, mean above minimum beside it; NLL column, Hamming column."""
    small, half = (MID - left - big - 2 * gap - 1.5) / 2, (height - between) / 2
    xs, y = X1 + left + big + gap, y + top
    return {"duet": (X1 + left, y, big, height),
            "mean_nll": (xs, y, small, half), "min_nll": (xs, y + half + between, small, half),
            "mean_hamming": (xs + small + gap, y, small, half), "min_hamming": (xs + small + gap, y + half + between, small, half)}


# b: every codebook of the example condition
c = B.Condition(int(ex.pool), ex.channel, ex.error_rate)
acc, val = c.accuracy(B.CODEBOOKS), c.surrogates(B.CODEBOOKS)
for o, b in boxes(0, gap, 7.0).items():
    ax, main = add_ax(*b), o == "duet"
    ax.scatter(acc, val[o], s=1.2 if main else 0.6, alpha=0.12, linewidths=0, color=COLOR[o], rasterized=True)
    r = B.spearman(val[o], acc.round(12))
    assert np.isclose(r, ex[f"rho_{o}"])
    ax.set_title(f"{NAME[o]}{', ' if main else chr(10)}ρ = {r:.2f}", fontsize=7, pad=2, linespacing=0.95, color=TITLE[o])
    ax.xaxis.set_major_locator(MaxNLocator(3 if main else 2)), ax.yaxis.set_major_locator(MaxNLocator(4 if main else 2, integer=o == "min_hamming"))
    if o.startswith("mean"):
        ax.tick_params(labelbottom=False)
    if main:
        ax.set_ylabel("Surrogate value", labelpad=2), ax.set_xlabel("Decoding accuracy", labelpad=2)
    if o == "min_nll":  # one label for both columns
        ax.set_xlabel("Decoding accuracy", labelpad=2, x=1 + gap / b[2] / 2)


def region(f, ref):
    """Outline of the area dominated by a front, down to the reference point."""
    pts, y0 = [tuple(ref)], ref[1]
    for a, b in f[np.argsort(-f[:, 0])]:
        pts += [(a, y0), (a, b)]
        y0 = b
    return np.array(pts + [(ref[0], y0)])


# d: fronts of the same condition, one search, five surrogates
f = fronts[(int(ex.pool), ex.channel, ex.error_rate)]
true, ref = f["true"], f["ref"]
span = true.max(0) - ref
print("codebooks on the fronts:", {o: len(f["true" if o == "true" else f"swap_{o}"]) for o in ["true", *NAME]})
for o, b in boxes(STEP, gap, 7.0).items():
    ax, p, main = add_ax(*b), f[f"swap_{o}"], o == "duet"
    p = p[(p > ref).all(1)]
    ax.add_patch(Polygon(region(true, ref), facecolor="0.87", edgecolor="none", zorder=1))
    ax.add_patch(Polygon(region(p, ref), facecolor=COLOR[o], alpha=0.38, edgecolor="none", zorder=2))
    ax.plot(*region(true, ref)[1:-1].T, color="black", linewidth=0.8 if main else 0.6, zorder=3)
    if main:
        ax.scatter(*true.T, s=3, color="black", linewidths=0, zorder=4)
    ax.scatter(*p.T, s=15 if main else 9, marker="o", color=COLOR[o], edgecolors="white", linewidths=0.4 if main else 0.3, zorder=5)
    ax.set_xlim(ref[0] - 0.05 * span[0], ref[0] + 1.06 * span[0]), ax.set_ylim(ref[1] - 0.05 * span[1], ref[1] + 1.08 * span[1])
    ax.set_title(f"{NAME[o]}{', ' if main else chr(10)}HVR = {ex[f'hvr_swap_{o}']:.2f}", fontsize=7, pad=2, linespacing=0.95, color=TITLE[o])
    ax.xaxis.set_major_locator(MaxNLocator(3 if main else 2)), ax.yaxis.set_major_locator(MaxNLocator(4 if main else 2))
    if o.startswith("mean"):
        ax.tick_params(labelbottom=False)
    if main:
        ax.set_ylabel("Mean score", labelpad=2), ax.set_xlabel("Decoding accuracy", labelpad=2)
    if o == "min_nll":
        ax.set_xlabel("Decoding accuracy", labelpad=2, x=1 + gap / b[2] / 2)

# c, e: all conditions
for y, key, label in [(0, "rho", "Spearman ρ"), (STEP, "hvr", "Hypervolume ratio")]:
    ax, names = add_ax(X2 + 21.5, y + 4.5, SIDE - 24.0, ROW - 14.0), KEYS[key]
    pos = np.arange(len(names))[::-1]
    bp = ax.boxplot([d[k] for k in names], positions=pos, orientation="horizontal", widths=0.62, patch_artist=True,
                    flierprops=dict(marker="o", markersize=1.5, markeredgewidth=0), medianprops=dict(color="black", linewidth=0.8),
                    whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7), boxprops=dict(linewidth=0.5))
    for b, fl, o in zip(bp["boxes"], bp["fliers"], NAME):
        b.set_facecolor(COLOR[o]), fl.set_markerfacecolor(COLOR[o])
    ax.axvline(1.0, color="0.5", linestyle="--", linewidth=0.8, zorder=0)
    ax.set_yticks(pos), ax.set_yticklabels(NAME.values()), ax.tick_params(axis="y", length=0)
    low = -0.2 if key == "rho" else 0.0
    assert d[names].min().min() > low
    ax.set_xlim(low, 1.04), ax.set_xticks([0, 0.5, 1.0]), ax.set_xlabel(label, x=0.5 if key == "rho" else 0.35)

FIGURES = OUTDIR / "figures"
FIGURES.mkdir(exist_ok=True)
save_panel(fig, FIGURES / "synthetic_enumeration.svg", FIGURES / "synthetic_enumeration.pdf", dpi=600)
save_panel(fig, FIGURES / "synthetic_enumeration.png", dpi=300, transparent=False, facecolor="white")
print("wrote", FIGURES / "synthetic_enumeration.{svg,pdf,png}")
