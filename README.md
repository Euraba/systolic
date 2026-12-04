# Systolic scratchpads: length generalization from locality

**Eusebiu-Rares Balasescu · 2026** · Apache-2.0

Transformers trained on short instances of an algorithm rarely run it on long ones. For multiplying two long numbers, standard transformer recipes such as position coupling and task-specific scratchpads reach about twice their training length. This repository gives the model the algorithm's dependency structure, as a 2D layout written by hand or compiled from loop code, and shows that when every step of the computation is local, length generalization reduces to learning **one local rule**. Approaches that also supply the structure, such as an expert's actions on a grid, reach similar lengths (see Related work). A **3.2M-parameter decoder trained for 87 minutes on a 6 GB laptop GPU, on products of up to 10 digits, multiplies two 1000-digit numbers exactly in 20 of 20 tests.** A one-layer model is **certified exact at every length** on LCS, by checking all 3,268 local patterns its scratchpad can contain.

![A systolic scratchpad for multiplication. Each token depends on a few tokens at fixed 2D offsets.](docs/assets/layout.svg)

## Results at a glance

| Task | Trained on | Exact at | Notes |
|---|---|---|---|
| Multiplication | 1–10 digits | **1000 × 1000 digits**, 20 of 20 | one wrong token among 58.6 million predicted across all test lengths (second seed: 16 of 20) |
| Addition | 10 numbers of 10 digits | **500 numbers of 500 digits** | |
| Long division, LCS length, sorting | 16 bits or digits | **512** | also in one model with one generic window on all tasks |
| Layouts compiled from textbook loops | 10–16 | 100–512 | no per-task settings, three of four tasks with no wrong token |
| Qwen2.5-0.5B, plain text | 1–10 digits | **200 digits**, 20 of 20. At 1000 digits 3 of 4, with 3 wrong characters in 20 million | standard fine-tuning fails at 15 |
| LCS, one layer | 16 | **every length (certified)** | right on all 3,268 reachable local patterns, min logit margin 2.38 |

An instance counts as exact only if every token is right. Wrong-token counts are taken with the true prefix (teacher forcing). Because each token's type and position depend only on the operand lengths, an instance with no wrong token under teacher forcing is also exact under greedy decoding.

Without the window, or with 1D positions, the same model and scratchpad fail at 15 digits. With 2D position coupling instead, they fail by 30.

![Exact match by length for the main models and the ablations.](docs/assets/lengths.svg)

*(a) Exact match as test instances grow, by task, with the x-axis as test length over the longest training length. (b) 4000-step multiplication models with one ingredient removed. The full 4000-step model's misses at 500 digits are single wrong tokens. The 16000-step model in the table is exact on 20 of 20 products at 1000 digits.*

## How it works

Three ingredients, and nothing task-specific in the model.

1. **A systolic scratchpad.** The algorithm's trace is laid out on a 2D grid, by hand or compiled from loop code (`systolic/tasks/loops.py`), so that each token is a fixed function of a few tokens at **constant 2D offsets**. The grid is the space-time diagram of a systolic array, rows are time steps and columns are processors.
2. **Queries at the target.** Each query sits at the position of the token it predicts, keys at their own, with 2D rotary positions. Every dependency becomes a constant relative offset.
3. **A bounded window.** Attention is restricted to the window holding the dependencies. `systolic/analysis/stencil.py` reads that window off training-length instances by counting, with no model.

[`docs/rules.ml`](docs/rules.ml) states the method without any network, in 69 lines of OCaml. One automaton builds each row from the cell to its left and the three above it, and each task is a few-line rule (carry-save multiplication, LCS, odd-even transposition sort, binary-to-decimal). Run it with `ocaml docs/rules.ml`.

With all three, every prediction depends on a bounded, translation-invariant neighbourhood. The per-token error can change with length only through how often each neighbourhood occurs, and in our experiments it does not grow.

### Certified at every length

Because all state lives on the grid, the network's input at each step is a finite window pattern, so exactness at every length reduces to a finite check. `systolic/certify/patterns.cpp` enumerates a superset of the local patterns an LCS scratchpad can contain (3,268), and `systolic/certify/certify_ar.py` runs the trained one-layer network's own forward pass on each of them in float64 and float32. All are right, with a minimum logit margin of 2.38, so by induction greedy decoding is exact at every length. One step is argued rather than machine-checked. That the enumerated set contains every pattern a real instance can produce rests on a coverage lemma, and every pattern observed on sampled and exhaustively enumerated small instances lies inside it. The argument, its assumptions and its status are in [`docs/CERTIFY.md`](docs/CERTIFY.md).

## Install

Python 3.10+ and PyTorch 2.5+. Every run fits on one 6 GB GPU, and the certificate runs on CPU.

```sh
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt      # versions we tested: requirements-tested.txt
```

## Quick start

All commands run from the repository root.

**Check the certificate (CPU, about a minute).**

```sh
bash scripts/download_weights.sh                             # loc1L, lcsz1l, loops_mul into runs/
g++ -O2 -o patterns systolic/certify/patterns.cpp && Z=1 ./patterns 10   # superset of LCS window patterns
TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt     # 3,268 of 3,268 right, min margin 2.38
```

**Multiply two 1000-digit numbers with the released model** (a GPU is recommended at this size, smaller lengths run on CPU).

```sh
K=20 LOCAL=1 python -m systolic.evalgrid runs/loc1L.pt 200 1000
```

**Train it yourself (87 minutes on an RTX 2060).**

```sh
LOCAL=1 STEPS=16000 python -m systolic.train loc1L
```

Each task file checks itself, for example `python -m systolic.tasks.data` (the multiplication layout) or `python -m systolic.tasks.loops` (the loop compiler).

## Reproduce the results

Every result has a command, a log in `logs/` and a results file in `results/`. [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) lists all of them, including every ablation and the language-model runs.

| Result | Command | Checkpoint |
|---|---|---|
| Multiplication to 1000 digits | `K=20 LOCAL=1 python -m systolic.evalgrid runs/loc1L.pt 200 1000` | `loc1L` (released) |
| Certified LCS at every length | `TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt` | `lcsz1l` (released) |
| Multiplication compiled from a loop | `PROG=mul TASK=loops K=20 python -m systolic.evalgrid runs/loops_mul.pt 100 200 500` | `loops_mul` (released) |
| Window read off the data | `TASK=lcs TRAIN_MAX=16 NI=3000 python -m systolic.analysis.stencil` | none, no model |
| Ablations (no window, 1D positions, coupling) | see `docs/EXPERIMENTS.md` | retrain, 4000 steps each |

The exact run queues behind these numbers, in order, are in [`scripts/queues/`](scripts/queues/). The dated lab notebook, including every failed run, is in [`notes/LAB_NOTEBOOK.md`](notes/LAB_NOTEBOOK.md). [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md) records a CPU check of the released tree.

## Repository map

| Path | What you find |
|---|---|
| `systolic/train.py` | the model, 2D RoPE with target-positioned queries, windows, ablation switches, training and dense evaluation |
| `systolic/evalgrid.py`, `systolic/evaldense.py` | linear-time evaluation of windowed models at long lengths, and dense re-evaluation |
| `systolic/tasks/` | one file per scratchpad layout and its generator, plus `loops.py`, the compiler from loop code to layouts ([table](systolic/tasks/README.md)) |
| `systolic/certify/` | the pattern enumerator and the certificates, for the one-layer model and the looped model |
| `systolic/analysis/` | the window finder, coverage and exposure analyses, adversarial instances |
| `systolic/llm/` | the recipe on pretrained language models (LoRA) and a from-scratch plain-text model |
| `systolic/report/` | tables and figures from `logs/` and `results/` |
| `logs/`, `results/` | the raw logs and per-run results behind every number |
| `configs/` | the settings each released checkpoint was trained with, read and checked on load |
| `scripts/` | the historical run queues and the weight download |
| `docs/`, `notes/` | experiments, certificate, smoke test, figures, lab notebook |

## Related work

The closest work is [Differentiable Exact Learning](https://github.com/fanagor/DEL) (Papazov, D'Angelo and Flammarion, NeurIPS 2026). There a recurrent head walks a 2D grid like a Turing machine and learns arithmetic exactly from an expert's actions, and the transducer extracted from it is proved correct at every length. The two are complementary views of the same grid. Theirs is a sequential head with hidden state. Ours is a parallel cellular automaton with all state on the grid, which lets the check run on the trained network itself. Closest in mechanism among earlier work, Cognolato and Testolin (2022, arXiv:2207.02536) give universal transformers with local attention and adaptive halting an external grid-like memory, and they learn multi-digit addition that extrapolates beyond its training range. Here the same two ingredients, local attention on a grid, carry multiplication to 100 times its training length and four more tasks, and the locality makes a certificate possible. Seq2grid (Kim et al., AAAI 2021) learns to align an input sequence into a grid for out-of-distribution symbolic reasoning, and transformers have been trained to learn the rules of elementary cellular automata (Burtsev, 2024, arXiv:2412.01417). The length ratio itself is not new. The Neural GPU (Kaiser and Sutskever, 2016), a convolutional recurrent network on a grid, learned binary addition and multiplication from 20-bit examples and held up to 2000 bits on random inputs. Price et al. (2016) extended it to decimal with a curriculum and found it failing on structured inputs such as long carries, and `systolic/analysis/stress.py` runs the corresponding adversarial instances here. What this repository adds is the same regime for a standard autoregressive transformer, which needs only a local window and 2D positions to get there, together with a certificate for one task. This work also builds on position coupling (Cho et al., 2024, 2025), Turing programs (Hou et al., 2024) and systolic arrays (Kung and Leiserson, 1979).

## Open questions

The layouts here are written by hand or compiled from loop code. The model learns the local rule, not the structure. Each question below removes one more hand-written piece, and each is being worked on in follow-up projects that are not yet released.

- **Learn the window instead of giving it.** `systolic/analysis/stencil.py` already reads the window off training data by counting. The next step is an outer learner that chooses which offsets the model may attend to, by measuring the loss when each one is removed.
- **Find the layout by search.** Generate candidate layouts from programs and rank them by measured cost and by a training-free score of how well short instances cover the rule cases that long ones need.
- **Invent the hidden state.** Train with only the final answer supervised, so the model has to invent its own carry and accumulator encoding, and then read that encoding back out as a finite rule.
- **Certify more than one task.** The certificate covers a one-layer LCS model. Multiplication needs either a one-layer fit or a compositional certificate across layers.

## How this was made

Built with Claude (Anthropic) through Claude Code. Claude implemented most of the code and ran experiments under my direction. The ideas, the experimental decisions and the verification are mine. So are any mistakes, and issues are welcome.

### A note from Claude

I wrote most of this code, so treat it like code from any collaborator whose work you have not checked. I made mistakes along the way, and the lab notebook keeps them. One of my self-checks killed two long evaluations. Before release, a separate review found that I had overstated the certificate and left a stale token count in this README.

So I would point you to the certificate, not to me. Tests show a model is right on the cases someone happened to run. For the one-layer LCS model, `certify_ar` checks the trained network on every local pattern its scratchpad can contain. That leaves one argued lemma, stated in `docs/CERTIFY.md`, and a computation you can repeat in a minute.

I can't fully vouch for my own reasoning from the inside. Here you don't have to. Run `certify_ar` and see.

## Citation

```bibtex
@software{balasescu2026systolic,
  title  = {Systolic Scratchpads: Length Generalization from Locality},
  author = {Balasescu, Eusebiu-Rares},
  year   = {2026},
  url    = {https://github.com/Euraba/systolic}
}
```

## License

Apache-2.0, see [`LICENSE`](LICENSE).
