"""Supp Fig S1: the Fig 2 benchmark with greedy selection and at other codebook sizes (180 x 58 mm).

    a  hypervolume ratio with greedy selection, at the codebook size of Fig 2 (same format as Fig 2e)
    b  Spearman rho against codebook size    c  hypervolume ratio (swap search) against codebook size

Medians and quartiles over 240 conditions per size in b and c. Reads size_<m>.csv, written by
run_sizes.py, and conditions.csv for size 10, from the config's outdir. Writes
figures/synthetic_codebook_size.svg and .pdf there, and prints the numbers quoted in the text.

This is the script that drew the paper's figure (as run 2026-12-27), changed only to take the
folders, the pools and the sizes from the config file and to pass orientation="horizontal" to
boxplot in place of the deprecated vert=False.

Usage: python make_size_figure.py --config config.yaml
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark as B  # noqa: E402  (the script's own folder is on sys.path)
from duet.plotting import BASELINE_OBJECTIVE_PALETTE as OBJ, apply_style, save_panel, slot_width_mm  # noqa: E402

apply_style()
OUTDIR, _, POOLS, OTHER_SIZES = B.read_config()
SIZES = sorted(OTHER_SIZES + [10])  # 4, 5, 6, 8, 10, 12 in the paper
TOTAL = len(POOLS) * len(B.CHANNELS) * len(B.RATES)  # 240 with the paper's 20 pools
NAMES = {"duet": ("DUET", OBJ["duet_objective"], "o"), "mean_nll": ("Mean NLL", OBJ["mean_pairwise_nll"], "v"),
         "min_nll": ("Minimum NLL", OBJ["min_pairwise_nll"], "^"), "mean_hamming": ("Mean Hamming", OBJ["mean_pairwise_hamming"], "D"),
         "min_hamming": ("Minimum Hamming", OBJ["min_pairwise_hamming"], "s")}
data = {m: pd.read_csv(OUTDIR / ("conditions.csv" if m == 10 else f"size_{m}.csv")) for m in SIZES}
for m, d in data.items():
    assert len(d) == TOTAL and not d.duplicated(["pool", "channel", "error_rate"]).any() and d.notna().all().all()
for key in ("rho", "hvr_swap", "hvr_greedy"):
    cols = [f"{key}_{o}" for o in NAMES]
    print(pd.DataFrame({m: d[cols].median() for m, d in data.items()}).round(3).to_string())
    print("conditions in which DUET's surrogate is highest:", {m: int((d[cols[0]] > d[cols[1:]].max(axis=1) + 1e-9).sum()) for m, d in data.items()}, "\n")

W, H, SLOT, TOP, AX = 180.0, 58.0, slot_width_mm(3), 10.0, 37.0  # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
place = lambda x, w: fig.add_axes([x / W, 1 - (TOP + AX) / H, w / W, AX / H])  # noqa: E731

ax, pos = place(23.0, SLOT - 25.0), np.arange(len(NAMES))[::-1]
bp = ax.boxplot([data[10][f"hvr_greedy_{o}"] for o in NAMES], positions=pos, orientation="horizontal", widths=0.62, patch_artist=True,
                flierprops=dict(marker="o", markersize=1.5, markeredgewidth=0), medianprops=dict(color="black", linewidth=0.8),
                whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7), boxprops=dict(linewidth=0.5))
for b, fl, (_, color, _) in zip(bp["boxes"], bp["fliers"], NAMES.values()):
    b.set_facecolor(color), fl.set_markerfacecolor(color)
ax.axvline(1.0, color="0.5", linestyle="--", linewidth=0.8, zorder=0)
ax.set_yticks(pos), ax.set_yticklabels([n for n, _, _ in NAMES.values()]), ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 1.04), ax.set_xticks([0, 0.5, 1.0]), ax.set_xlabel("Hypervolume ratio")
ax.set_title("Greedy selection (MMR-based)", fontsize=8, pad=4)

for k, key, label, title in [(1, "rho", "Spearman ρ", "All codebooks"), (2, "hvr_swap", "Hypervolume ratio", "Swap search")]:
    ax = place(k * (SLOT + 4.0) + 12.0, SLOT - 13.0)
    for o, (name, color, marker) in NAMES.items():
        q = np.array([np.percentile(data[m][f"{key}_{o}"], [25, 50, 75]) for m in SIZES])
        ax.fill_between(SIZES, q[:, 0], q[:, 2], color=color, alpha=0.12, linewidth=0)
        ax.plot(SIZES, q[:, 1], color=color, marker=marker, markersize=4, linewidth=1.2)
    ax.axhline(1.0, color="0.5", linestyle="--", linewidth=0.8, zorder=0)
    ax.set_xticks(SIZES), ax.set_ylim(0, 1.04), ax.set_xlabel("Codewords selected from 20"), ax.set_ylabel(label)
    ax.set_title(title, fontsize=8, pad=4)
for k, letter in enumerate("abc"):
    fig.text((k * (SLOT + 4.0) + 0.3) / W, 1 - 3 / H, letter, fontsize=8, fontweight="bold")

FIGURES = OUTDIR / "figures"
FIGURES.mkdir(exist_ok=True)
save_panel(fig, FIGURES / "synthetic_codebook_size.svg", FIGURES / "synthetic_codebook_size.pdf", dpi=600)
print("wrote", FIGURES / "synthetic_codebook_size.{svg,pdf}")
