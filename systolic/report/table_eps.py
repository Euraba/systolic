"""Per-length per-token error eps = wrong / predicted tokens with 95% Poisson intervals -> results/report/eps.tex.
Source: results/grid_<run>.jsonl (evalgrid.py; the first line per length is used, repeats have the same instances)."""

import json, math, os

os.makedirs("results/report", exist_ok=True)

COLS = [100, 200, 500, 1000]
ROWS = [
    ("1--3", "loc1t3"),
    ("1--3, $3\\times3$ window", "loc1t3w11"),
    ("1--4", "loc1t4"),
    ("1--4, 26,800 steps", "loc1t4L"),
    ("1--4, 50\\% 4-digit $a$", "q4_0.5"),
    ("1--4, 80\\%", "q4_0.8"),
    ("1--4, all", "q4_1.0"),
    ("1--4, $3\\times3$ window", "loc1t4w11"),
    ("1--5", "loc1t5"),
    ("1--6", "loc1t6"),
    ("1--7", "loc1t7"),
    ("1--10, two layers, 4k steps", "nl2"),
    ("1--10, $5\\times9$ window, 4k steps", "win2"),
]


def poisson_ci(
    k, z=1.96
):  # Wilson-Hilferty approximation to the exact (Garwood) interval; exact upper bound at k = 0
    lo = 0.0 if k == 0 else k * (1 - 1 / (9 * k) - z / (3 * math.sqrt(k))) ** 3
    hi = (
        -math.log(0.025)
        if k == 0
        else (k + 1) * (1 - 1 / (9 * (k + 1)) + z / (3 * math.sqrt(k + 1))) ** 3
    )
    return lo, hi


def fmt(w, n):
    lo, hi = poisson_ci(w)
    e = math.floor(math.log10((w or hi) / n))
    s = lambda x: f"{x / n / 10**e:.1f}"
    return (
        f"$<{s(hi)}\\cdot10^{{{e}}}$"
        if w == 0
        else f"${s(w)}\\,({s(lo)}\\text{{--}}{s(hi)})\\cdot10^{{{e}}}$"
    )


def cells(run):
    r = {}
    for l in open(f"results/grid_{run}.jsonl"):
        d = json.loads(l)
        r.setdefault(d["n"], (d["wrong_tokens"], d["predicted_tokens"]))
    return [fmt(*r[c]) if c in r else "--" for c in COLS]


if __name__ == "__main__":
    lo, hi = poisson_ci(10)
    assert abs(lo - 4.795) < 0.1 and abs(hi - 18.39) < 0.2, (
        lo,
        hi,
    )  # exact Garwood: 4.795, 18.39
    out = [
        "\\begin{tabular}{l" + "l" * len(COLS) + "}",
        "\\toprule",
        "Training range, variant & " + " & ".join(map(str, COLS)) + " \\\\",
        "\\midrule",
    ]
    out += [f"{name} & " + " & ".join(cells(run)) + " \\\\" for name, run in ROWS]
    out += ["\\bottomrule", "\\end{tabular}"]
    open("results/report/eps.tex", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
