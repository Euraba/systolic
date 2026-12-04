# Experiments: every script and every command

Everything is synthetic, and the data generators are the task files. Requires Python 3, PyTorch (tested 2.14), safetensors,
and matplotlib (figures only). Every run below fits on one 6 GB GPU, and the certificates run on CPU.

Run every command from the repo root. Each script is a module of the `systolic` package and runs as
`python -m systolic.<module>`. All configuration is through environment variables, as shown. Training writes
`runs/<name>.pt`, `runs/<name>.json` (the settings the model was trained with) and `results/<name>.jsonl`. Any script
given a `.pt` reads its settings file first, from next to the checkpoint or from `configs/` for the released ones, fills
in every variable you left unset and stops if one you set disagrees (`systolic/ckptcfg.py`). Checkpoints trained before
this have no settings file, so for those the variables in the commands below are still needed. Lines with `{"eval": ...}` go to stdout, so redirect them to
`logs/<name>.log` for the report scripts. The exact queues that produced the committed `logs/` and `results/` are in
`scripts/queues/`.

## Files

Core (`systolic/`)

- `train.py`: model, 2D RoPE with target-positioned queries, windows (`LOCAL`), ablations (`ROPE`, `QOWN`, `POS1D`, `WIN`,
  `ARCH=mlp`), training and dense evaluation. `TASK=<file in systolic/tasks/>` picks the task (default `data`, multiplication).
- `evalgrid.py`: linear-time evaluation of windowed models at long lengths (`K` instances per length, `NxM` for shapes).
  Appends to `results/grid_<checkpoint>.jsonl`.
- `evaldense.py`: re-evaluation of any checkpoint with the dense forward pass and `K` instances per length.

Tasks (`systolic/tasks/`, see [its README](../systolic/tasks/README.md) for the table)

- `data.py` (multiplication), `add.py`, `div.py`, `lcs.py` (binary counter), `lcs_dec.py` (decimal counter), `sortt.py`:
  scratchpad layouts and generators. `python -m systolic.tasks.<task>` runs each file's self-check.
- `multi.py`: all five tasks in one model with one generic 5x5 window.
- `b2d.py`, `mul1d.py`, `mulrc.py`: binary to decimal (space-time layout), one-row-prompt and ripple-carry multiplication.
- `loops.py`: layouts compiled from loop code. A tracer runs a doubly nested loop (`PROG=mul|b2d|d2b|bsort`, use with `TASK=loops`).
- `data_q.py`: multiplication with a skewed length mix (the exposure test).
- `lcsz.py`: `lcs.py` with a given zero token at column 0 of every counter row, the padding a one-layer model needs
  so that every input of the rule sits on an occupied window slot.

Specification (`docs/`)

- `rules.ml`: an executable OCaml spec. The scratchpads are one cellular automaton plus a few-line rule per task
  (multiplication, LCS, sorting, binary to decimal), checked against direct computation on 20,000 random instances each
  (`ocaml docs/rules.ml`). It is not part of the Python package.

Certificates (`systolic/certify/`, CPU only, see [CERTIFY.md](CERTIFY.md))

- `patterns.cpp`, `certify_ar.py`: the certificate for the one-layer scratchpad model on LCS.
- `looped.py`, `certify_looped.py`: the looped (cellular automaton) version on LCS and its certificate.

Analysis (`systolic/analysis/`)

- `stencil.py`: reads the window off training-length instances with no model.
- `coverage.py` (window shapes, exposure, value support), `deps.py` (unseen update inputs), `shift.py` (column-sum shift):
  what sets the per-token error.
- `mech.py`: gradient share by offset (effective receptive field).
- `stress.py`: adversarial instances. `cmp_soft.py`: truncated vs dense soft-window evaluation.

Pretrained and text models (`systolic/llm/`)

- `qwen_sys.py`, `qwen_text.py`, `diag_text.py`: pretrained LMs with LoRA (field tokens, plain text, per-character diagnosis).
- `text_small.py`: a from-scratch model on the plain-text rendering.

Report (`systolic/report/`)

- `table_mult.py`, `table_seeds.py`, `table_qwen.py`, `table_eps.py` (per-length error with Poisson intervals),
  `fig_layout.py`, `fig_lengths.py`: tables and figures from `logs/` and `results/`, written to `results/report/`.

## Main experiments

Multiplication (the main result, exact to 1000 x 1000 digits)

```
LOCAL=1 STEPS=4000 python -m systolic.train loc1
LOCAL=1 STEPS=16000 python -m systolic.train loc1L
SEED=2 LOCAL=1 STEPS=16000 python -m systolic.train loc1Ls2
LOCAL=1 TRAIN_MAX=5 STEPS=8000 EVALS=5,10,20,50,100 python -m systolic.train loc1t5
K=100 LOCAL=1 python -m systolic.evalgrid runs/loc1L.pt 20 50 100 500
K=20  LOCAL=1 python -m systolic.evalgrid runs/loc1L.pt 200 1000 1000x10 10x1000 300x50 50x300
```

Other tasks

```
TASK=add   LOCAL=1 TRAIN_MAX=10 BS=96 STEPS=8000  python -m systolic.train add1
TASK=div   LOCAL=1 TRAIN_MAX=16 BS=48 STEPS=12000 python -m systolic.train div1
TASK=lcs   LOCAL=1 TRAIN_MAX=16 BS=64 STEPS=12000 python -m systolic.train lcs2
TASK=sortt LOCAL=1 TRAIN_MAX=16 BS=96 STEPS=6000  python -m systolic.train sort1
TASK=div LOCAL=1 K=30 python -m systolic.evalgrid runs/div1.pt 512x32 512x128 512x256 512x384   # long quotients
TASK=div LOCAL=1 K=30 python -m systolic.evalgrid runs/div1.pt 512      # likewise add (500), lcs, sortt (512)
```

One model, one window, all tasks

```
TASK=multi BS=32 STEPS=30000 EVALS=10,20,50 python -m systolic.train joint
TASK=multi EVAL_TASK=div LOCAL=1 K=10 python -m systolic.evalgrid runs/joint.pt 32 64 128 256 512
```

Ablations (4000 steps each unless stated)

```
LOCAL=0 python -m systolic.train loc0                    # no window
LOCAL=2 python -m systolic.train band                    # row band
LOCAL=3 EVALS=10,15,20,30,50,75 python -m systolic.train soft       # learned distance penalty
LOCAL=4 SLOPE=3 EVALS=10,15,20,30,50,75 python -m systolic.train steep3   # fixed penalty (also SLOPE=6, 10)
LOCAL=1 ROPE=1d python -m systolic.train win1d           # exact window, 1D rotary positions
LOCAL=1 ROPE=none python -m systolic.train winnope       # exact window, no positional encoding
LOCAL=1 QOWN=1 python -m systolic.train winqown          # exact window, queries at their own position
WIN=2,4 LOCAL=1 python -m systolic.train win2            # larger windows (WIN=4,8: win4)
QOWN=1 LOCAL=0 python -m systolic.train qown; POS1D=1 LOCAL=0 python -m systolic.train pos1d; QOWN=1 LOCAL=2 python -m systolic.train bandown
ARCH=mlp EVALS=10,15,20,30,50,75,100,200 python -m systolic.train mlpwin   # no attention
POSABS=128 ROPE=none LOCAL=0 python -m systolic.train pc2d      # 2D position coupling baseline
POSABS=128 ROPE=none LOCAL=0 STEPS=16000 python -m systolic.train pc2dL; LOCAL=0 STEPS=16000 python -m systolic.train loc0L   # equal budget
SSMAX=1 LOCAL=0 python -m systolic.train ssmax                   # scalable-softmax baseline
LOCAL=4 SLOPE=6 K=20 python -m systolic.evaldense runs/steep6.pt 75 100   # more test instances, dense pass
LOCAL=4 SLOPE=6 WIN=4,8 K=20 python -m systolic.evalgrid runs/steep6.pt 100 200   # penalty models, keys beyond 4 rows / 8 cols dropped
LOCAL=4 SLOPE=6 WIN=4,8 python -m systolic.analysis.cmp_soft runs/steep6.pt 50 4   # that evaluator vs the dense pass
LOCAL=1 P=300 python -m systolic.analysis.mech runs/loc1L.pt 50          # gradient share by offset (effective receptive field)
NL=4 LOCAL=1 EVALS=10,20,50 python -m systolic.train nl4                    # depth
SEED=1 LOCAL=1 python -m systolic.train abl_full_s1   # extra seeds (also LOCAL=0, ROPE=1d, LOCAL=2; SEED=2); python -m systolic.report.table_seeds
TASK=mulrc LOCAL=1 STEPS=8000 python -m systolic.train mulrc   # alternative layout: ripple-carry schoolbook (mulrc.py)
TASK=mul1d LOCAL=1 STEPS=8000 python -m systolic.train mul1d   # both operands in one prompt row (mul1d.py)
NOTYPE=1 LOCAL=1 python -m systolic.train notype               # not told the next token's type
TASK=div LOCAL=0 TRAIN_MAX=16 BS=48 STEPS=12000 EVALS=16,24,32,48 python -m systolic.train div_loc0   # no window (also add, lcs, sortt)
```

New algorithm, layouts compiled from loops, robustness

```
TASK=b2d WIN=1,2 TRAIN_MAX=12 STEPS=8000 EVALS=12,16,24,32,48,64 python -m systolic.train b2d   # binary to decimal (b2d.py), space-time layout
TASK=b2d WIN=1,2 TRAIN_MAX=12 python -m systolic.evalgrid runs/b2d.pt 128 256 512 1000         # (LOCAL=0: b2d_loc0)
STEPS=8000 BS=64 ACC=4 EVALS=10,15,20,30,50,100,200 python -m systolic.llm.text_small textsmall   # from scratch, plain text (no types or fields)
TASK=b2d WIN=1,2 TRAIN_MAX=12 python -m systolic.analysis.stress runs/b2d.pt   # adversarial instances (also TASK=data|add|div|lcs)
python -m systolic.tasks.loops                                                 # layouts compiled from loop code: self-check
PROG=mul TASK=loops STEPS=8000 EVALS=10,15,20,30,50,75 python -m systolic.train loops_mul   # also PROG=b2d TRAIN_MAX=12; PROG=bsort TRAIN_MAX=16; PROG=d2b BS=48 STEPS=12000
PROG=mul TASK=loops K=20 python -m systolic.evalgrid runs/loops_mul.pt 100 200 500
```

What sets the per-token error (training range, exposure, coverage)

```
LOCAL=1 TRAIN_MAX=4 STEPS=8000 EVALS=5,10,20,50 python -m systolic.train loc1t4   # training range (also 3, 6, 7; STEPS=26800: loc1t4L)
LOCAL=1 K=20 python -m systolic.evalgrid runs/loc1t4.pt 100 200 500 1000
TASK=data_q Q=0.8 QN=4 TRAIN_MAX=4 LOCAL=1 STEPS=8000 python -m systolic.train q4_0.8   # skewed mix (also Q=0.5, 1.0); WIN=1,1: 3x3 window
TRAIN_MAX=4 N=8000 python -m systolic.analysis.coverage; TRAIN_MAX=4 python -m systolic.analysis.deps; python -m systolic.analysis.shift
TASK=lcs TRAIN_MAX=16 NI=3000 python -m systolic.analysis.stencil             # read the window off the data, no model
```

Certified at every length (CPU only, see [CERTIFY.md](CERTIFY.md))

```
g++ -O2 -o patterns systolic/certify/patterns.cpp
Z=1 ./patterns 10      # sound superset of lcsz.py's local patterns -> results/lcsz_patterns.bin (without Z=1: lcs.py's)
OMP_NUM_THREADS=8 TASK=lcsz NL=1 D=128 NH=8 WIN=1,1 NOTYPE=1 DEV=cpu BS=64 STEPS=8000 TRAIN_MAX=16 EVALS=16,24,32,48,64 python -m systolic.train lcsz1l
TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt
REL=1 TASK=lcsz NL=1 D=128 NH=8 WIN=1,1 NOTYPE=1 DEV=cpu K=10 python -m systolic.evalgrid runs/lcsz1l.pt 64 128 256 512
```

The model has 1 layer and 211k parameters. `TASK=lcs ... lcs1l` is the unpadded comparison, which does not fit.
`certify_ar` checks the model on every pattern, with margins at several absolute positions (`P=0` is the relative
computation). `REL=1 evalgrid` rotates each key by its offset from the target, so no absolute position enters the
arithmetic. That is the function the certificate covers.

The looped version

```
MODE=ca python -m systolic.certify.looped                                  # discrete write-once state, about 1 min of training
MODE=ca python -m systolic.certify.certify_looped results/looped_ca.pt     # checks all 3,132 neighbourhoods
MODE=latent python -m systolic.certify.looped                              # also MODE=noisy, MODE=outcome (continuous state, about 13 min each)
```

Pretrained LMs
`QWEN` is a local snapshot dir or a Hugging Face model id already in the HF cache (`HF_HOME` / `HF_HUB_CACHE`).
The default is `QWEN=Qwen/Qwen2.5-0.5B` (fetch it first with `huggingface-cli download Qwen/Qwen2.5-0.5B`).

```
MODE=sys STEPS=10000 EVALS=10,20,50,100,200 python -m systolic.llm.qwen_text qtextL      # plain text, recipe
MODE=std STEPS=3000  EVALS=10,15,20,30      python -m systolic.llm.qwen_text qtextstd    # plain text, standard fine-tuning
MODE=sys WIN1D=1 STEPS=3000 EVALS=10,15,20,30,50 python -m systolic.llm.qwen_text qtextwin1d   # 2D window, Qwen's 1D positions
MODE=sys NOWIN=1 STEPS=3000 EVALS=10,15,20,30 python -m systolic.llm.qwen_text qtextnowin   # 2D positions, no window
CKPT=runs/qtextL.pt MODE=sys K=20 EVALS=100,200 python -m systolic.llm.qwen_text qtextL_eval20   # re-evaluate, K instances
SEED=1 MODE=sys STEPS=10000 K=20 EVALS=10,20,50,100,200 python -m systolic.llm.qwen_text qtextL_s1   # second training seed
CKPT=runs/qtextL.pt MODE=sys K=8 EVALS=300 python -m systolic.llm.qwen_text qtextL_eval300
STREAM=1 CKPT=runs/qtextL.pt MODE=sys K=4 EVALS=500 python -m systolic.llm.qwen_text qtextL_eval500   # streaming evaluator, memory linear in a line; also EVALS=1000
TASK=sortt TRAIN_MAX=16 MODE=sys STEPS=3000 EVALS=16,32,64,128 python -m systolic.llm.qwen_text qtextsort   # also TASK=lcs, TASK=add
TASK=b2d WIN=1,2 TRAIN_MAX=12 MODE=sys STEPS=3000 EVALS=12,16,32,64,128,256 python -m systolic.llm.qwen_text qtext_b2d   # multiplication's window; STEPS=10000 EVALS=16,32,64,128,256 -> qtext_b2dL
QWEN=HuggingFaceTB/SmolLM2-360M MODE=sys STEPS=10000 EVALS=10,15,20,30,50,100,200 python -m systolic.llm.qwen_text stextL
MODE=sys STEPS=3000 BS=16 python -m systolic.llm.qwen_sys qsys; MODE=std STEPS=3000 BS=16 python -m systolic.llm.qwen_sys qstd   # field tokens
CKPT=runs/qtext.pt python -m systolic.llm.diag_text 20 3                    # where the wrong characters are
```

Tables and figures (from the committed `logs/` and `results/`, written to `results/report/`)

```
python -m systolic.report.table_mult; python -m systolic.report.table_seeds; python -m systolic.report.table_qwen
python -m systolic.report.table_eps; python -m systolic.report.fig_layout; python -m systolic.report.fig_lengths
```

Second seeds use the prefix `SEED=1` (or `SEED=2`). Test instances are drawn with fixed seeds per length.
