# Certification: a trained model, proved exact at every length

Goal theorem: for every n and every valid instance of size n, greedy decoding with the trained model M reproduces
the scratchpad exactly. Status per node: todo / doing / done / blocked.

## C1. Reduce "all lengths" to "all local patterns" (proof, no compute)

- C1a. done. Dependence lemma (systolic/train.py, 1 layer): the prediction for token t is a function of
  pattern(t) = (content of token t-1, type of token t, {(offset, content) : earlier keys with offset in W}).
  Input x_{t-1} = type_emb + next_emb(type t) + field embeddings of token t-1; attention keys are tokens <= t-1
  within W of the target position; RoPE scores depend on the offset only (q rotated by target pos, k by own pos).
  Note: for a row's first cell, token t-1 lies outside W but its content still enters through the residual.
- C1b. done. systolic/evalgrid.py REL=1 rotates each key by its offset from the target (the nbr slot's offset) and leaves the query
  unrotated: the same scores as absolute rotations (checked to 7e-7) with no position in the arithmetic. systolic/certify/certify_ar.py
  evaluates the patterns at target (0, 0) (= relative) and at (P, P) up to 1e6 to measure the float32 drift of absolute angles.
- C1c. done (statement + proof in systolic/certify/certify_ar.py docstring). Induction: if M is right on every pattern in S, and S contains every reachable pattern, then greedy
  decoding is exact at every n (prefix correct => pattern(t) reachable => prediction correct).
- Multi-layer: the pattern grows to radius (layers x W) and the count explodes, so certify 1 layer first (one attention
  layer suffices for a systolic scratchpad, given padding). Fallback target: ARCH=mlp (mlpwin), a function of the window content by construction
  (multiplication: exact to 100, 3 of 4 at 200).

## C2. The pattern set S (sound superset of the reachable patterns)

- C2a. done. Task and window: LCS with the 3x3 window from systolic/analysis/stencil.py; all 8 neighbours can be earlier (C2d).
  A free product over cell options (X: 16, A: 2, B: 2, K: 4, absent: 1) would be ~25^9, far too big: S must come
  from the rule (C2b), and the reachable set is only ~3k (C2d).
- C2b. done (systolic/certify/patterns.cpp regions(), 1.5 min). Sound superset S_free: every target of every instance appears, with
  the same pattern, in a region of at most 3x3 X cells (or 3 counter rows) whose sides are real edges or cuts with
  free incoming values (dh from above, dv from the left, counter digits/increments); targets with an earlier neighbour
  beyond a cut are skipped; a previous token outside the region takes every possible value of its type (X: a fixed
  to its row's digit, dh = dv = 1 only if a = b; counter: d + inc <= 2). Result: |S_free| = 3,324, 0 conflicts,
  contains all 2,934 observed patterns. Sandwich 2,934 <= |Reach| <= 3,324 does not close: ~370 of the 390 extras
  are row-start targets whose previous token (the last cell of the row above) is constrained globally (e.g. row 1:
  L(1,m) >= L(1,1)), which local enumeration cannot see. Not needed for soundness: certify on all of S_free.
  Coverage lemma (every real target is unskipped in some region) is argued, not machine-checked; consistent with
  "every observed pattern is in S_free".
- C2c. done. Labels: each region target's own content, computed by the rule; deterministic (0 conflicts).
  Certification set: results/lcs_patterns.bin, 3,324 records of 52 bytes (46 pattern, 5 label, 1 = observed).
- C2d. done (systolic/certify/patterns.cpp, C++, 7 s). With the 3x3 window the pattern is (token t-1, next type, earlier tokens at all
  8 neighbours: A prompt cells come before every X, so (+1,-1) is earlier). 0 conflicts anywhere (the pattern
  determines the label: C1a holds). Exhaustive n, m <= 8: 2,900 distinct; 200k random training-range instances
  (<= 16): 2,934; long instances (32..512): every occurrence is in the training-range set. The universe is ~3k
  patterns, so C4 is ~3k model evaluations. Exhaustive to 11 (10-19): 2,930 at 9, 2,934 at 10 and 11 -> saturated.

## C3. The model

- C3a. done (CPU; GPU held by another project). lcs1l (NL=1 D=128 NH=8 WIN=1,1 NOTYPE=1, 211k params, BS 64, 8k steps):
  loss plateau 0.013 at steps 500-1000, em10 0. Cause: the counter rows' column-0 cell has no left neighbour, and a one-layer
  softmax over present keys cannot see an empty slot (the padding assumption: every rule input on an occupied slot). systolic/tasks/lcsz.py: a given zero token Z at column 0
  of every counter row, so every rule input is on an occupied slot; systolic/certify/patterns.cpp Z=1 -> results/lcsz_patterns.bin (2,884 observed,
  saturates at 10; superset 3,268, 384 region-only; 0 conflicts). lcsz1l (same recipe, 8k steps, 98 CPU min): loss 1e-5, dense exact at
  16/24/32/48 (16 each) and 64 (4); evalgrid REL=1 and REL=0: 10/10 at 64, 128, 256, 512, 0 wrong of 3.57M (logs/evalgrid_lcsz1l_*.log).
  lcs1l (no padding) stopped at step 1600: loss 0.0137, em10 = 0 (the unpadded comparison).
- C3b. done. systolic/certify/certify_ar.py builds each pattern as a 9-token sequence (pads far away, present neighbours at their offsets,
  previous token as the query outside the window) and runs train.Model's own forward pass on it, in float64 and float32;
  a one-layer model's keys are input embeddings, so this equals the decoding-time computation by construction.

## C4. The check

- C4a. done (logs/certify_lcsz1l.log). `TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt`: right on 3,268 of 3,268 (X 2,620, K 648), min logit
  margin 2.385 (X 9.05, K 2.38; region-only 2.38) in float64 and float32 at target (0, 0) -> exact at every length. fp32 drift of absolute
  rotary angles: max |margin32 - margin64| 4.6e-5 at P <= 1e3, 2.5e-4 at 1e4, 3.5e-3 at 1e5, 1.4e-2 at 1e6 (margin never below 2.384).
- C4b. not needed (no failures). On failures: unreachable (refine C2b) or real counterexample.
- C4c. not needed (no failures). Counterexample-guided training (CEGIS): add failing patterns to training, retrain, re-verify. Uniform
  weight over S is the minimax/DRO objective over pattern frequencies, so this loop is also the DRO experiment.

## CL. Looped (systolic) model: done, CPU only (systolic/certify/looped.py, systolic/certify/certify_looped.py)

- One transformer block (3x3 local attention with learned offset embeddings, MLP; 14k parameters; no positions at all)
  applied once per loop to every cell of the LCS grid; the input (a_i, b_j) is re-read each loop. Discrete state between
  loops (argmax, re-embedded), write-once cells: a blank cell computes when its left and upper neighbours are computed,
  so the loop runs the anti-diagonal wavefront, n+m-1 loops (the scratchpad decodes n*m tokens). Trained on n, m <= 10,
  one loop at a time on true states, 2000 steps, 56 s on CPU. Exact on every test grid up to 256x256 (511 loops), and
  stays put for as many loops again.
- Certificate: a predicted (blank) cell's neighbourhood holds its characters, which edges it touches, and three
  dependency cells (up-left, up, left) that follow the wavefront and, once computed, are the rule applied to free cut
  values. Superset 3,132 neighbourhoods (contains every one of 2,089 seen on real instances); model right on all 3,132,
  min logit margin 2.53 -> exact at every size. No C1b (no positions, nothing drifts with position) and no row-start
  token (the AR certificate's 390 extras): the looped form certifies more cleanly than the scratchpad.
- Without write-once (computed cells re-predicted): also exact to 256, but the neighbourhood universe does not saturate
  (14.8k at training range, 64x64 adds 3.1k), so no closed certificate.
- Continuous state between loops (same block, BPTT, a loss on every loop, 13 min): 15/16 at 10, 4/16 at 16, 0/8 at 32,
  49% cells wrong at 64. State noise in training: 5/16 at 16, 0/8 at 32. Answer only (last row after the last loop, as
  Fan et al.): 13/16 at 10, 7/16 at 16, 0/8 at 32. The argmax between loops is what generalizes (the discrete state keeps every step a function of a bounded
  neighbourhood).

## C5. Stretch

- Multi-layer or decimal-digit tasks: compositional certificates (finite abstract states per layer), interval bounds.

## C6. Saturation of the pattern set

- Z=1 exhaustive to 11: 2,884 at 10 and 11 (saturated; logs/patternsz11.log). Region-only patterns: 384 = 372 table-row
  starts + 12 counter-row starts. No prior certification of a trained transformer at all lengths was found (2026-10-18
  search). CA identification (Yang & Billings 2000) is the closest prior work for C2.

## Reproduce

```
g++ -O2 -o patterns systolic/certify/patterns.cpp && Z=1 ./patterns 10      # -> results/lcsz_patterns.bin
TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt               # 3,268 of 3,268, min margin 2.385
MODE=ca python -m systolic.certify.looped && MODE=ca python -m systolic.certify.certify_looped results/looped_ca.pt
```
