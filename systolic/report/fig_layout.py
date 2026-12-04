"""Figure: the multiplication scratchpad for 347 x 86 laid out on its 2D grid, one predicted cell with its attention window
and dependencies -> results/report/layout.pdf."""

import os
import matplotlib

os.makedirs("results/report", exist_ok=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from systolic.tasks.data import make

a, b, n, m = 347, 86, 3, 2
T, ans = make(a, b, n, m)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
COL = {"A": "#d9e6f2", "B": "#d9e6f2", "R": "#f6e3c7", "X": "#ffffff", "F": "#e3f1df"}


def label(t):
    ty, f1, f2, f3, f4 = t[:5]
    return {
        "A": f"a={f1}",
        "B": f"b={f2}",
        "R": f"b={f2}\np={f3}",
        "X": f"a{f1} b{f2}\nS{f3} C{f4}",
        "F": f"d={f3}\nc={f4}",
    }[ty]


for k, t in enumerate(T):
    r, c = t[5], t[6]
    x, y = c, -r
    ax.add_patch(
        Rectangle(
            (x - 0.47, y - 0.42),
            0.94,
            0.84,
            facecolor=COL[t[0]],
            edgecolor="#555555",
            lw=0.6,
        )
    )
    ax.text(
        x,
        y + 0.05,
        label(t),
        ha="center",
        va="center",
        fontsize=6.3,
        family="monospace",
    )
    ax.text(
        x + 0.43,
        y - 0.38,
        str(k + 1),
        ha="right",
        va="bottom",
        fontsize=4.8,
        color="#888888",
    )
tr, tc = 2, 1  # the predicted cell
ax.add_patch(
    Rectangle(
        (tc - 2.5, -tr - 1.5),
        5,
        3,
        facecolor="none",
        edgecolor="#c0392b",
        lw=1.2,
        ls="--",
    )
)
ax.add_patch(
    Rectangle(
        (tc - 0.47, -tr - 0.42),
        0.94,
        0.84,
        facecolor="none",
        edgecolor="#c0392b",
        lw=1.8,
    )
)
for r, c in [(tr - 1, tc - 1), (tr - 1, tc), (tr - 1, tc + 1), (tr, tc - 1)]:
    ax.add_patch(
        FancyArrowPatch(
            (c, -r),
            (tc, -tr),
            arrowstyle="-|>",
            mutation_scale=7,
            color="#c0392b",
            lw=0.8,
            shrinkA=9,
            shrinkB=11,
        )
    )
ax.text(
    -2.45,
    0.0,
    "prompt: a (row 0)",
    fontsize=6.5,
    va="center",
    ha="left",
    color="#2c5f8a",
)
ax.text(
    n + 0.65,
    -tr,
    "window of the\npredicted cell",
    fontsize=6.5,
    color="#c0392b",
    va="center",
)
ax.text(n + 0.65, -(m + 1), f"{a} x {b} = {a * b}", fontsize=7, va="center")
ax.set_xlim(-2.6, n + 3.2)
ax.set_ylim(-(m + 1) - 0.6, 0.6)
ax.set_aspect("equal")
ax.axis("off")
plt.tight_layout(pad=0.1)
plt.savefig("results/report/layout.pdf")
