"""Fig 2a: the benchmark problem, drawn with a hand-made pool.

The codewords and scores are chosen for clarity; they are not one of the benchmark's random
pools, and the caption says so. The ten selected codewords are regular stripes, any two of which
differ in 4 or 8 bits. Four high scorers are skipped because each is the codeword above it with
two neighboring bits exchanged; the last six are skipped for their low scores.

check() asserts these claims and scores the drawing with the benchmark's exact rule in its 12
channel and error-rate conditions: the selected ten decode better than the ten highest scores,
and no other ten of this pool are at least as good on both objectives and better on one.
"""
import itertools

import numpy as np
from matplotlib.patches import Rectangle

from duet.plotting import OKABE_ITO
from duet.plotting.palette import sequential_shades

POOL = [  # codeword, score, selected
    ("11110000", 0.97, True),
    ("11101000", 0.94, False),
    ("01010101", 0.91, True),
    ("11000011", 0.89, True),
    ("11000101", 0.86, False),
    ("00110011", 0.82, True),
    ("10101010", 0.80, True),
    ("10101001", 0.78, False),
    ("00111100", 0.74, True),
    ("00111010", 0.72, False),
    ("11001100", 0.70, True),
    ("00001111", 0.67, True),
    ("10011001", 0.65, True),
    ("01100110", 0.61, True),
    ("01101001", 0.46, False),
    ("11010010", 0.37, False),
    ("00011101", 0.31, False),
    ("10110100", 0.22, False),
    ("01001011", 0.14, False),
    ("11010111", 0.07, False),
]
LOOKALIKE = [(0, 1), (3, 4), (6, 7), (8, 9)]
SCORE = OKABE_ITO["bluish_green"]
SCORE_PALE = sequential_shades(SCORE, 3)[0]


def check():
    import benchmark as B

    X = np.array([[int(b) for b in w] for w, _, _ in POOL], np.int8)
    score = np.array([s for _, s, _ in POOL])
    pick, top = np.flatnonzero([c for _, _, c in POOL]), np.arange(10)
    ham = (X[:, None] != X[None]).sum(-1)
    assert len({w for w, _, _ in POOL}) == 20 and len(pick) == 10 and (np.diff(score) < 0).all()
    assert {ham[i, j] for i, j in itertools.combinations(pick, 2)} == {4, 8}
    assert all(ham[i, j] == 2 and POOL[i][2] and not POOL[j][2] for i, j in LOOKALIKE)
    cb = B.CODEBOOKS
    rival = cb[score[cb].mean(1) >= score[pick].mean() - 1e-9]  # only these could be as good on both
    s = score[rival].mean(1)
    me, hi = (np.flatnonzero((rival == c).all(1))[0] for c in (pick, top))
    for channel, rate in itertools.product(B.CHANNELS, B.RATES):
        acc = B.Condition(1, channel, rate, pool_data=(X, score)).accuracy(rival)
        better = (acc > acc[me] + 1e-9) | ((acc > acc[me] - 1e-9) & (s > s[me] + 1e-9))
        assert not better.any() and acc[me] > acc[hi], (channel, rate)


def draw(ov, x0=0.0):
    """Draw into an axes in mm (y down) with the left edge at x0; 42 mm wide, 105 mm tall."""
    cw, pitch, h, bar = 2.1, 2.3, 1.85, 13.0  # cell width, row pitch, row height, length of a score of 1
    x = x0 + 5.3
    bx = x + 8 * cw + 1.6
    gx, sx, mid = x + 4 * cw, bx + bar / 2, x0 + 21.0

    def text(tx, ty, s, **k):
        ov.text(tx, ty, s, **({"fontsize": 7, "ha": "center", "va": "center", "color": "0.15", "linespacing": 1.05} | k))

    def row(y, word, score, on):
        for j, b in enumerate(word):
            ov.add_patch(Rectangle((x + j * cw, y), cw, h, facecolor=("0.2" if on else "0.7") if b == "1" else "white",
                                   edgecolor="0.55" if on else "0.8", linewidth=0.25))
        ov.add_patch(Rectangle((bx, y), bar * score, h, facecolor=SCORE if on else SCORE_PALE, edgecolor="none"))

    def arrow(ax_x, y0, y1):
        ov.annotate("", xy=(ax_x, y1), xytext=(ax_x, y0), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.45", shrinkA=0, shrinkB=0, mutation_scale=6))

    text(mid, 2.2, "Candidate codewords", fontsize=8)
    text(gx, 6.7, "Codeword"), text(sx, 6.7, "Score", color=SCORE)
    for i, r in enumerate(POOL):
        row(9.0 + i * pitch, *r)
    arrow(mid, 56.0, 60.0)
    text(mid, 62.6, "Selected codebook", fontsize=8)
    for i, r in enumerate(r for r in POOL if r[2]):
        row(65.6 + i * pitch, *r)
    arrow(gx, 89.6, 93.2), arrow(sx, 89.6, 93.2)
    text(gx, 95.5, "Objective 1", color="0.45"), text(sx, 95.5, "Objective 2", color="0.45")
    text(gx, 100.4, "Decoding\naccuracy", fontsize=8), text(sx, 100.4, "Mean\nscore", fontsize=8, color=SCORE)
