# CPU smoke test (2026-12-03)

Run on a clean `git archive` of this repository, with the three release checkpoints from
`dist/weights/` copied into `runs/`. No GPU (`CUDA_VISIBLE_DEVICES=`), `OMP_NUM_THREADS=8`, Python 3.13.0, torch 2.14.1
(see `requirements-tested.txt`), GCC 16.2.1, OCaml 5.5.0. Every command ran from the repo root and exited 0. Total wall
time about 10 minutes, most of it the looped model's evaluation up to 256 x 256.

| step | command | outcome | time |
|---|---|---|---|
| checksums | `cd runs && sha256sum -c SHA256SUMS` | 3 of 3 OK | 0 s |
| layout self-checks | `python -m systolic.tasks.<task>` for `data add div lcs lcs_dec sortt lcsz b2d mul1d mulrc multi loops` | all 12 pass (e.g. `data`: "15 tokens for 2x2; 10501 for 100x100; all checks pass") | 0-4 s each |
| rule spec | `ocaml docs/rules.ml` | "multiplication, LCS, sorting, binary to decimal: 20000 random instances each, all exact" | 4 s |
| compile | `python -m py_compile` on every file in `systolic/` | all compile | 0 s |
| imports | `python -c "import systolic.<m>"` for the package, `train`, every task, `certify.certify_ar`, `certify.certify_looped`, `certify.looped`, `analysis.stencil`, and `evalgrid` (with `DEV=cpu`) | all import. The other modules run their experiment at import (no `__main__` guard) or load LM weights, so they are covered by `py_compile` and by the runs below | 0-2 s each |
| build | `g++ -O2 -o patterns systolic/certify/patterns.cpp` | builds | 4 s |
| pattern set | `Z=1 ./patterns 10` | exhaustive n, m <= 10: 2,884 patterns, 0 conflicts. Superset 3,268. Long instances 32..512 add nothing. The rewritten `results/lcsz_patterns.bin` is byte-identical to the committed one (SHA-256 `fdaf23e3...a384`) | 86 s |
| certificate | `TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt` | Target at (0, 0), float64 and float32. Right on 3,268 of 3,268, min margin 2.385 (X 9.05, K 2.38) -> exact at every length. Same at P = 10 .. 1e6 (float32 margin 2.384 to 2.388, fp32-fp64 drift 1.36e-2 at 1e6) | 4 s |
| training | `DEV=cpu LOCAL=1 STEPS=50 EVALS=10 python -m systolic.train smoke50` (main multiplication config, 50 steps) | 3.185 M params, runs end to end, writes `runs/smoke50.pt` and `results/smoke50.jsonl` (em 0 at 50 steps, as expected) | 102 s |
| long evaluation | `DEV=cpu LOCAL=1 K=2 python -m systolic.evalgrid runs/loc1L.pt 20 50 100` | 2/2 exact at 20, 50, 100 digits, 0 wrong of 26,826 predicted tokens | 4 s |
| compiled layout | `DEV=cpu PROG=mul TASK=loops K=2 python -m systolic.evalgrid runs/loops_mul.pt 20 50` | 2/2 exact at 20 and 50, 0 wrong | 2 s |
| certified function | `REL=1 TASK=lcsz NL=1 D=128 NH=8 WIN=1,1 NOTYPE=1 DEV=cpu K=2 python -m systolic.evalgrid runs/lcsz1l.pt 64` | 2/2 exact at 64, 0 wrong of 9,088 | 2 s |
| looped model | `MODE=ca python -m systolic.certify.looped` | trained in 56 s. Exact at every test size from 10 x 10 to 256 x 256 (511 loops), and stable for twice the loops. Built-in check: right on 3,100 of 3,100 observed neighbourhoods, min margin 2.53 | 344 s |
| looped certificate | `MODE=ca python -m systolic.certify.certify_looped results/looped_ca.pt` | sound superset 3,132 neighbourhoods, right on 3,132, min logit margin 2.533 -> exact at every size | 2 s |
| report | `python -m systolic.report.<r>` for `table_mult table_seeds table_qwen table_eps fig_layout fig_lengths` | all run from the committed `logs/` and `results/` and write `results/report/`. The five `.tex` tables are byte-identical to those of the original write-up | 0-2 s each |
| settings files | the `evalgrid`, `certify_ar` runs above with no model variables set, then with `D=256` on `lcsz1l` and `PROG=b2d` on `loops_mul` | the same results with no variables. The wrong ones stop with `trained with D=128` and `trained with PROG=mul` | 0-4 s each |
| text control | `DEV=cpu QWEN=/nonexistent python -c "import systolic.llm.text_small"` | imports | 1 s |
| path scan | `rg '/home/'` over the tree | no match | 0 s |
| email scan | `rg` for e-mail addresses over the tree | no match | 0 s |
| key scan | `rg` for API keys, tokens, private keys and `key = "..."` assignments | no match | 0 s |
| paper scan | `find` for `.tex`, `.pdf`, `.bib`, `paper/` in the archive, `git ls-tree` for `paper/`, `trading/`, `cl/`, `PAPERS.md`, `.claude/` | none | 0 s |

Notes

- `train` on CPU prints a harmless warning that CUDA autocast is disabled.
- `DEV` defaults to `cuda`. On a machine without a GPU, set `DEV=cpu` for `train`, `evalgrid` and the analysis scripts
  (`certify_ar` sets it itself).
- `evalgrid` appends to `results/grid_<checkpoint>.jsonl`. Run it on a copy if you want the committed results untouched.
- Not covered on CPU: the pretrained-LM scripts (`systolic.llm.qwen_sys`, `qwen_text`, `diag_text`), which need a GPU
  and the Qwen2.5-0.5B weights. They pass `py_compile`. `text_small` imports without Qwen installed.
