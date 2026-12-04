"""Figure: exact match vs test length. (a) SysPad on each task, length as a multiple of the longest training instance;
(b) multiplication ablations (4k steps each) -> results/report/lengths.pdf. Palette: validated reference categorical slots 1-4
(dataviz skill), direct labels + distinct markers as secondary encoding."""

import json, os

os.makedirs("results/report", exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MK = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def results(
    run,
):  # {length: exact-match fraction}; square instances; the larger sample wins
    r = {}
    if os.path.exists(f"logs/{run}.log"):
        for l in open(f"logs/{run}.log"):
            if l.startswith('{"eval"'):
                d = json.loads(l)
                r[d["eval"]] = (d["em"], 16)
    if os.path.exists(f"results/grid_{run}.jsonl"):
        for l in open(f"results/grid_{run}.jsonl"):
            d = json.loads(l)
            if d.get("m", d["n"]) == d["n"] and d["k"] >= r.get(d["n"], (0, 0))[1]:
                r[d["n"]] = (d["em"], d["k"])
    return {k: v[0] for k, v in sorted(r.items())}


def panel(ax, series, xlabel, title, legend_loc):
    for i, (name, pts) in enumerate(series):
        if not pts:
            continue
        xs, ys = list(pts), [100 * v for v in pts.values()]
        ax.plot(
            xs,
            ys,
            color=C[i],
            lw=1.6,
            marker=MK[i],
            ms=4.5,
            mec="#fcfcfb",
            mew=0.8,
            zorder=3 + i,
            label=name,
        )
    ax.legend(
        loc=legend_loc,
        fontsize=6.3,
        frameon=False,
        labelcolor=INK,
        handlelength=1.6,
        borderaxespad=0.2,
    )
    ax.set_xscale("log")
    ax.set_ylim(-6, 106)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel(xlabel, fontsize=7.5, color=MUTED)
    ax.set_title(title, fontsize=8, color=INK, loc="left")
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(labelsize=7, colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw=dict(wspace=0.3))
scale = lambda d, f: {k / f: v for k, v in d.items()}
panel(
    a,
    [
        ("multiplication (train $\\leq$10 digits)", scale(results("loc1L"), 10)),
        ("multiplication (train $\\leq$5)", scale(results("loc1t5"), 5)),
        ("division (train $\\leq$16 bits)", scale(results("div1"), 16)),
        ("LCS (train $\\leq$16)", scale(results("lcs2"), 16)),
        ("addition of $n$ numbers (train $\\leq$10)", scale(results("add1"), 10)),
        ("sorting (train $\\leq$16)", scale(results("sort1"), 16)),
    ],
    "test length / longest training length",
    "(a) SysPad on five algorithms",
    "lower left",
)
panel(
    b,
    [
        ("full model", results("loc1")),
        ("row-band window", results("band")),
        ("no window", results("loc0")),
        ("1D positions, no window", results("pos1d")),
    ],
    "digits per operand",
    "(b) multiplication: one ingredient removed",
    "center right",
)
a.set_ylabel("exact match (%)", fontsize=7.5, color=MUTED)
a.set_xlim(0.8, 260)
b.set_xlim(8, 1400)
plt.savefig("results/report/lengths.pdf", bbox_inches="tight", pad_inches=0.02)
print(
    {
        n: results(n)
        for n in ("loc1L", "loc1t5", "div1", "lcs2", "loc1", "band", "loc0", "pos1d")
    }
)
