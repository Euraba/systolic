"""Multiplication table (exact match vs operand digits) -> results/report/mult.tex. Sources: logs/<run>.log
(dense evals, 'eval' lines), logs/dense20_<run>.log (evaldense.py) and results/grid_<run>.jsonl (linear-time evals at long lengths)."""

import json, os

os.makedirs("results/report", exist_ok=True)

COLS = [10, 15, 20, 50, 75, 100, 200, 300, 500, 1000]
ROWS = [
    ("\\ours{}, 4k steps (22 min)", "loc1"),
    ("\\ours{}, 16k steps (87 min)", "loc1L"),
    ("\\ours{}, 16k steps, second seed", "loc1Ls2"),
    ("\\ours{}, trained on 1--5 digits, 8k steps", "loc1t5"),
    ("\\ours{}, both operands in the prompt row, 8k steps", "mul1d"),
    ("MLP on the window tokens (no attention), 4k steps", "mlpwin"),
    ("\\multicolumn{11}{l}{\\emph{Ablations of \\ours{}, 4k steps each}}", None),
    ("\\quad window twice as large ($5\\times9$ cells)", "win2"),
    ("\\quad window four times as large ($9\\times17$)", "win4"),
    ("\\quad window kept, 1D rotary positions", "win1d"),
    ("\\quad window kept, no positional encoding$^\\dagger$", "winnope"),
    ("\\quad window kept, queries at their own position$^\\dagger$", "winqown"),
    ("\\quad window: row band (adjacent rows, all columns)", "band"),
    ("\\quad window: none", "loc0"),
    ("\\quad learned 2D distance penalty instead of the window", "soft"),
    ("\\quad fixed distance penalty, 3 nats per step", "steep3"),
    ("\\quad fixed distance penalty, 6 nats per step", "steep6"),
    ("\\quad fixed distance penalty, 10 nats per step", "steep10"),
    ("\\quad no window, 2D position coupling$^\\dagger$", "pc2d"),
    ("\\quad no window, scalable softmax", "ssmax"),
    ("\\quad no window, 1D positions", "pos1d"),
]


def results(run):
    r = {}
    if os.path.exists(f"logs/{run}.log"):
        for l in open(f"logs/{run}.log"):
            if l.startswith('{"eval"'):
                d = json.loads(l)
                r[d["eval"]] = (d["em"], 16 if d["eval"] <= 50 else 4)
    if os.path.exists(
        f"logs/dense20_{run}.log"
    ):  # evaldense.py re-evaluation with more instances
        for l in open(f"logs/dense20_{run}.log"):
            if l.startswith('{"n"'):
                d = json.loads(l)
                r[d["n"]] = (d["em"], d["k"])
    if os.path.exists(f"results/grid_{run}.jsonl"):
        for l in open(f"results/grid_{run}.jsonl"):
            d = json.loads(l)
            if (
                d.get("m", d["n"]) == d["n"] and d["k"] > r.get(d["n"], (0, 0))[1]
            ):  # square; largest sample (dense on ties)
                r[d["n"]] = (d["em"], d["k"])
    return r


with open("results/report/mult.tex", "w") as f:
    f.write(
        "\\begin{tabular}{l"
        + "r" * len(COLS)
        + "}\n\\toprule\nDigits ($n\\times n$) & "
        + " & ".join(map(str, COLS))
        + " \\\\\n\\midrule\n"
    )
    for name, run in ROWS:
        if run is None:
            f.write(name + " \\\\\n")
            continue
        r = results(run)
        if not r:
            continue
        f.write(
            name
            + " & "
            + " & ".join(f"{100 * r[c][0]:.0f}" if c in r else "--" for c in COLS)
            + " \\\\\n"
        )
    f.write("\\bottomrule\n\\end{tabular}\n")
print(open("results/report/mult.tex").read())
