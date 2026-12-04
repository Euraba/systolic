"""Seed table -> results/report/seeds.tex: % exact per test length for three training seeds of the full recipe
and of the three ablations that remove the window, the 2D positions or bound only the rows (4000 steps each)."""

import json, os

os.makedirs("results/report", exist_ok=True)

COLS = [10, 15, 20, 30, 50, 75, 100]
ROWS = [
    ("\\ours{}", ["loc1", "abl_full_s1", "abl_full_s2"]),
    ("window: none", ["loc0", "abl_loc0_s1", "abl_loc0_s2"]),
    ("window kept, 1D rotary positions", ["win1d", "abl_win1d_s1", "abl_win1d_s2"]),
    ("window: row band", ["band", "abl_band_s1", "abl_band_s2"]),
]


def evals(run):
    if not os.path.exists(f"logs/{run}.log"):
        return {}
    r = {
        d["eval"]: d["em"]
        for d in (
            json.loads(l) for l in open(f"logs/{run}.log") if l.startswith('{"eval"')
        )
    }
    if os.path.exists(f"logs/dense20_{run}.log"):  # evaldense.py, 20 instances
        r.update(
            {
                d["n"]: d["em"]
                for d in (
                    json.loads(l)
                    for l in open(f"logs/dense20_{run}.log")
                    if l.startswith('{"n"')
                )
            }
        )
    return r


with open("results/report/seeds.tex", "w") as f:
    f.write(
        "\\begin{tabular}{ll"
        + "r" * len(COLS)
        + "}\n\\toprule\n & Seed & "
        + " & ".join(map(str, COLS))
        + " \\\\\n\\midrule\n"
    )
    for name, runs in ROWS:
        for s, run in enumerate(runs):
            r = evals(run)
            if r:
                f.write(
                    (name if s == 0 else "")
                    + f" & {s} & "
                    + " & ".join(f"{100 * r[c]:.0f}" if c in r else "--" for c in COLS)
                    + " \\\\\n"
                )
    f.write("\\bottomrule\n\\end{tabular}\n")
print(open("results/report/seeds.tex").read())
