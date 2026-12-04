"""Pretrained-LLM tables (LoRA; recipe vs standard fine-tuning): results/report/qwen.tex (plain text: Qwen2.5-0.5B, SmolLM2-360M)
and results/report/qwen_field.tex (Qwen with field tokens). Later logs in a row override earlier ones (qtext_eval:
fp32 re-evaluation of qtext)."""

import json, os

os.makedirs("results/report", exist_ok=True)
COLS = [10, 15, 20, 30, 50, 75, 100, 200]
TABLES = {
    "qwen": [
        ("\\multicolumn{9}{l}{\\emph{Qwen2.5-0.5B}}", []),
        ("\\quad Standard fine-tuning (1D RoPE, causal), 3k steps", ["qtextstd"]),
        (
            "\\quad Standard fine-tuning, 10k steps (LR $3\\cdot10^{-4}$)",
            ["qtextstdL3"],
        ),
        ("\\quad 2D window, Qwen's own 1D positions, 3k steps", ["qtextwin1d"]),
        ("\\quad 2D positions, no window, 3k steps", ["qtextnowin"]),
        ("\\quad \\ours{} recipe, 3k steps", ["qtext", "qtext_eval"]),
        ("\\quad \\ours{} recipe, 10k steps", ["qtextL", "qtextL_eval20"]),
        ("\\multicolumn{9}{l}{\\emph{SmolLM2-360M} (Llama architecture)}", []),
        ("\\quad Standard fine-tuning (1D RoPE, causal), 3k steps", ["stextstd"]),
        ("\\quad \\ours{} recipe, 10k steps", ["stextL"]),
    ],
    "qwen_field": [
        ("Standard fine-tuning (1D RoPE, causal), 3k steps", ["qstd"]),
        ("\\ours{} recipe, 3k steps", ["qsys"]),
        ("\\ours{} recipe, 10k steps", ["qsysL", "qsysL_eval"]),
    ],
}
for out, rows in TABLES.items():
    with open(f"results/report/{out}.tex", "w") as f:
        f.write(
            "\\begin{tabular}{l"
            + "r" * len(COLS)
            + "}\n\\toprule\nDigits ($n\\times n$) & "
            + " & ".join(map(str, COLS))
            + " \\\\\n\\midrule\n"
        )
        for name, runs in rows:
            r = {}
            for run in runs:
                if os.path.exists(f"logs/{run}.log"):
                    for l in open(f"logs/{run}.log"):
                        if l.startswith('{"eval"'):
                            d = json.loads(l)
                            r[d["eval"]] = d["em"]
            if not runs:
                f.write(name + " \\\\\n")
            elif r:
                f.write(
                    name
                    + " & "
                    + " & ".join(f"{100 * r[c]:.0f}" if c in r else "--" for c in COLS)
                    + " \\\\\n"
                )
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(open(f"results/report/{out}.tex").read())
