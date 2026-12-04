# Systolic scratchpads (started 2026-10-14 00:10, pivot from the KV-cache project)

> This is the raw dated lab log, kept as written at the time (times are local, entries are terse).
> The README and `docs/EXPERIMENTS.md` summarize the results. Mentions of the paper, its sections, tables, appendices
> (App) and propositions (Prop) refer to a write-up that is not released. Entries about writing, fitting or reviewing
> that write-up were removed. Every experimental statement and number is as logged. File paths follow the current
> layout (`systolic/`, `docs/`). `scratchpad/` files were throwaway tests and are not in the repo.
> Failed runs, wrong predictions and dead ends are kept on purpose.

Goal: length generalization on multi-digit multiplication with a small transformer (prior best ~2-3x: Cho et al. ICLR'25
scratchpad + multi-level position coupling; self-improvement 5->10 digits). Layout: shift-and-add with carry-save
accumulator (systolic/tasks/data.py); every token depends on tokens at constant 2D offsets. Model: 3.2M-param decoder, 2D RoPE (row/col
halves), queries at the predicted token's position, keys at their own; LOCAL=1 masks to |drow|<=1, |dcol|<=2.

## Results

- loc1 (LOCAL=1, train n,m<=10, 4000 steps, 22 min): exact match 1.0 at 10..50 (16 samples each), 75 and 100 (4 each).
  -> 10x length generalization (100x100-digit products exact).
- loc0 (LOCAL=0, plain causal attention): running.

## Next

- linear-time grid attention for LOCAL=1 eval at 200..1000 digits; more samples; asymmetric n != m
- 1D-scratchpad / no-2D ablations; baselines (position coupling, Cho et al. format)
- other systolic algorithms: sorting (odd-even transposition), division?, GCD?; theory statement
- Grid evaluator (linear-time, == masked attention to 2e-5): loc1 exact 8/8 at 200x200 and 300x300; 500x500 2/3 (the
  failure = ONE wrong token of 252,501: an arithmetic slip, S=0 predicted 6 at conf .64; not positional).
- Prior work (same training range 1-10 x 1-10): Cho et al. ICLR'25 (63M params, tri-level position coupling + 2-stage
  scratchpad): up to 20x15 digits at median EM >= 78.55% (30x30 grid tested). Sabbaghi et al. 2024: N x (<=3)-digit only.
- loc0 (no mask, plain causal attention, same layout + 2D RoPE): step 1000 em10 1.0, em20 0.0 -> locality of attention
  (bounded key set) is essential, not just the layout (ties to the KV-cache dilution lesson).
- systolic/tasks/div.py: binary restoring long division (pass A borrow chain L->R, pass B select R->L); verified 3000 cases <= 40 bits.
  Queued: div1 (TASK=div LOCAL=1 TRAIN_MAX=16, 8000 steps) + grid eval at 64..512 bits.

## Theory sketch (locality => length generalization)

Model inputs carry no absolute position (field + next-type embeddings); q.k with RoPE depends only on relative 2D
offsets; LOCAL restricts each query to keys within window W of the target cell. => the logits at a target cell are a
function of the token contents in the causal part of the L-fold window cone p + W + ... + W (L times), with their
relative positions. If the true scratchpad is systolic (each token = f(tokens in W)), then (i) the set of local
configurations at any length is the set seen at training lengths (interior: translation invariance; boundaries: rows
1/last, columns 0/n appear in every instance), and (ii) for random operands the interior configuration distribution is
length-independent => per-token error eps is length-independent and P(sample exact) = (1-eps)^{#tokens}.
Empirically: loc1 500x500 failure = 1 wrong token in 252,501 (eps ~ 1e-6). loc0 (no mask): em20 = 0 through step 3000.

- systolic/tasks/lcs.py (LCS of binary strings: difference DP dh,dv in {0,1} + decimal counter rows); verified 2000 cases; queued lcs1 after div1.
- loc1L (LOCAL=1, 16000 steps, 87 min): exact 10..100 (dense eval); grid eval exact 10/10 at 100, 200, 500 digits
  (500x500 = 252,501 tokens, 50x the training length). 1000x1000 queued (lean evaluator, verified == dense to 1e-5).
- loc0 final: exact at 10 only; 0 at 15, 20, 30, 50, 75, 100.
- 02:50 loc1L 1000x1000: exact 3/3 (1,005,001 tokens, 16 s each) -> 100x the training length.
- pos1d (1D RoPE over sequence index, plain causal): exact at 10, 0 at 15..100.
- Ablation design fix: qown without a window = no-window (already fails) -> added LOCAL=2 row band (|drow|<=1, any col):
  band (target queries) tests column locality/dilution; bandown (own-position queries) isolates target positioning.
- Queue order now: qown, band, bandown, div1(+grid), lcs1(+grid), big evals (K=100 at 20/50/100, K=20 at 200/500 and
  asymmetric 1000x10, 10x1000, 300x50, 50x300, K=5 at 1000).
- band (LOCAL=2, target queries): exact 10, 15; 0 at 20..100. qown (no window): exact 10 only.
- div1 OOM at step 0 (BS=128 x 577 tokens); requeued at the end with BS=48, 12000 steps, EVALS<=48. bandown: 0 everywhere (cannot learn row starts).
- 05:30 lcs1 (decimal counter): exact 10,15,20; 30: 1/16; 50+: 0. ALL errors in counter row k=1 (tens digit 2 predicted
  1): training LCS <= 16 never shows a tens digit > 1 -> local-configuration coverage, not locality. DP cells (X) exact.
  -> systolic/tasks/lcs.py now uses a binary counter (every bit row same rule, values seen); old = systolic/tasks/lcs_dec.py. lcs2 queued.
- big eval loc1L: 100/100 exact at 20, 50, 100 digits; 0 wrong of 1.34M predicted tokens.
- 05:31 loc1L big evals: 20/20 at 200 and 500, 20/20 at 1000x10, 10x1000, 300x50, 50x300; 5/5 at 1000x1000. Zero wrong tokens in ~13M predicted.
- 07:15 div1 (BS=48, 12k steps, train <= 16 bits): dense exact 16..48 bits; grid exact 10/10 at 64, 128, 256 bits
  (0 wrong of 1.7M tokens). First grid run showed 0% = evaluator BUG: division's X prompt column skips rows, so prompt
  queries had no key in their window -> NaN softmax propagated; fused SDPA returns 0 there. Fixed (nan_to_num), verified
  == dense to 1.5e-5. Mult/LCS evals unaffected (no fully masked rows). 512 bits queued.
- lcs2 OOM in backward (my concurrent division evals at 07:10). Requeued at the end: BS=64, 12k steps. Rule: no hand-run GPU evals next to training jobs here either.
- 07:56 loc1s1 (seed 1, 8k steps): exact 10..100 dense; grid 20/20 at 100, 200, 500 (0 wrong of 6M tokens).
- 08:16 loc1t5 (train 1-5 digits, 8k steps): exact 5..100 (dense) and 20/20 at 100 (grid); 200: 15/20 (6 wrong of 812k);
  500: 10/20 (18 wrong of 5.03M). eps ~ 7e-6 / 3.6e-6; (1-eps)^T: 0.74 vs 0.75 observed at 200, 0.41 vs 0.50 at 500.
- 08:17 div1 512x512 bits: 5/5 exact (526,337 tokens, 0 wrong of 2.6M) -> 32x.
- 09:38 lcs2 (binary counter, BS=64, 12k steps): exact 16..50 dense; grid 10/10 at 64, 128, 256 and 3/3 at 512 (0 wrong of 1.7M) -> 32x.

## Status 2026-10-14 09:45

All headline numbers are in results/grid_*.jsonl and logs/*.log. Open items a reviewer may ask for: a soft alternative to
the hard window (e.g. 2D ALiBi / temperature), a re-implementation of a prior method under our budget, more tasks.

- 10:05 soft (LOCAL=3, learned 2D ALiBi slopes, no mask): exact 10 only; slopes stay at init (1..1/128) -> near-global
  heads remain; the model does not discover locality. Queued: add1 (multi-operand addition), steep3 (fixed slope 3).
- Cho et al. ICLR'25 multi-operand addition: train 2-10 operands x 1-10 digits (500k samples); >= 90% median EM up to 30 operands x 30 digits (2-layer model; 6-layer: >= 67.8%).
- 11:04 add1 (multi-operand addition, train <= 10 operands x <= 10 digits, 8k steps): exact 10/10 at 100x100, 200x200,
  500x500 (504,006 tokens), 1000-digit pairs, 1000 operands x 10 digits, 100x10, 10x100; 0 wrong tokens.
- 11:29 steep3 (fixed slope 3 per row/col, all heads, no mask): exact 10, 15: 2/16, 20+: 0 -> hard window necessary.
- 11:40 stress tests (results/stress.jsonl): 23/23 adversarial cases exact, 0 wrong tokens ((10^1000-1)^2, 500x(10^500-1), (2^512-1)/(2^256-1), LCS identical/complementary/alternating 512).
- 12:21 sort1 (odd-even transposition, train <= 16): exact 16..64 dense; 10/10 at 128, 256, 512 (0 wrong) -> 32x.

## Status 2026-10-14 12:30

Summary: 5 tasks (multiplication 100x, addition 50x length+count, division 32x,
LCS 32x, sorting 32x), ablations incl. learned/fixed soft distance penalties (fail), stress tests (23/23 exact),
Prop. 1 (stationarity) + Prop. 2 (expressivity with a finite window). Remaining reviewer asks: learned layouts,
pretrained-LLM demonstration, more seeds per task.

- 12:45 queue4: nl1, nl2 (depth), then qsys/qstd (Qwen2.5-0.5B + LoRA r16: recipe vs standard fine-tuning; rotary pairs
  keep frequencies, even pairs row / odd pairs col), then second seeds add/sort/lcs/div.
- 13:00 depth: nl1 (1 layer) cannot fit (loss plateau 0.044, em10 0). nl2 (2 layers, 4k steps): exact 10, 20: 15/16,
  50: 8/16, 100: 1/10, 200/500: 0; per-token error 2.9e-4 at 100, 3.1e-4 at 200, 3.1e-4 at 500 = constant (Prop 1).
- 13:17 qsys (Qwen2.5-0.5B + LoRA r16, recipe, 3000 steps x 16): exact 10: 16/16, 15: 15/16, 20: 16/16, 30: 14/16, 50: 14/16, 75: 1/4, 100: 2/4.
- 13:34 qstd (same Qwen, LoRA, standard fine-tuning: 1D RoPE, causal, own positions): 10: 15/16, 15..50: 0.
- 14:34 add1s1 (seed 1): exact 10..50 dense; 10/10 at 100, 200, 500 (0 wrong).
- 15:21 sort1s1 (seed 1): exact 16..64; 10/10 at 128, 256, 512 (0 wrong).
- 16:39 lcs2s1 (seed 1): exact 16..50; 10/10 at 64, 128, 256, 512 (0 wrong of 3.6M predicted).
- 17:00 NEW systolic/llm/qwen_text.py: plain-text scratchpads on Qwen (native char tokens, frozen embeddings/tied head, LoRA).
  Positions read off the text: (newlines before, chars since last newline); cells = 4 field chars + ' '; given =
  prompt cells + leading pads + newline after prompt rows. Window WR lines x (5*WC+4) chars. Renders mult/add/sort/lcs
  in row-major order (div is boustrophedon: not renderable). Linear-time window evaluator model.window(), startup
  check vs dense. Queued: qtext (sys) after div1s1; qtextstd (std) at the end. Also WIN env (systolic/train.py) + win2/win4.
- 18:19 div1s1 (seed 1): exact 16..48; 10/10 at 64, 128, 256, 512 (0 wrong). qtext started: window-vs-dense max logit diff 0.33 at init (fp16, 24 layers; check), 1.1 s/step.
- 19:20 qtext (plain text, Qwen 0.5B, LoRA, 3000 steps BS 8, 57 min): em20 0 until step 2000, 1.0 from 2250 (just
  undertrained). Final (fp32 window eval): 10/15/20: 16/16, 0 wrong; 30: 15/16 (1 wrong char); 50: 11/16 (5);
  100: 4/8 (10 wrong of 413k); 200: 0/8 (23 wrong of 1.63M). eps ~1.4-2.5e-5 per char, flat in length.
  Window vs dense: same predictions on 3x 20-digit (0 wrong both), max logit diff 0.09 (fp32 window).
- 19:35 Queue after qsysL: win2, win4, qtextstd, qtextadd (TASK=add text), qtextL (10k steps). ~8h total.
- 21:06 qsysL (field Qwen 10k steps): exact 10/20/50 (16/16 each), 100 (4/4).
  win2 (window 2x: |dr|<=2,|dc|<=4; 4k steps): exact to 75; grid 100: 8/10 (2 wrong /103k), 200: 4/10 (11/406k).
  win4 (4x: 4,8): 94% at 15, 44% at 30, 0 from 75; grid eps 2.3e-3 (100), 2.8e-3 (200): flat but 100x higher.
  Reading: a window covering most of a <=10-digit training grid sees its edges; interior windows at long lengths
  are rare in training -> keep the window small relative to training instances.
- 21:15 qsysL_eval K=16 queued at end. systolic/llm/qwen_sys.py: CKPT eval-only + K env.
- 22:38 qtextstd (plain text, std 1D RoPE causal, 3k): 10: 16/16; 15/20/30: 0 (2710/7502/21574 wrong chars). qtextadd running, exact 10/20 at step 750.
- 23:45 qtextadd (plain text addition, Qwen, 3k steps, 97 min): 10/20/50: 16/16, 100: 8/8, 0 wrong chars. qtextadd_eval (200) queued at end.
- 03:00 (Oct 15) qtextL (plain text mult, Qwen, 10k steps, 3.2h): exact 10/20/50 (16/16), 100 (8/8), 200 (8/8),
  0 wrong chars (1.63M predicted at 200; 205,227 chars/product = 260x longest training text).
  qsysL_eval (field Qwen 10k): 15/16 at 100. qtextadd_eval 200 OOM -> window(): nbr int32 chunked, no delta buffer;
  rerunning (with a qtext_check at 20/50 to confirm unchanged results).
- 03:10 qtext_check: window evaluator after memory fix reproduces 20: 16/16, 50: 11/16 (5 wrong). qtextadd_eval 200x200: 8/8, 0 wrong (408,432 chars, 304x). queue5 started: qtextsort, qtextlcs (text, TRAIN_MAX 16).
- 07:45 qtextsort (plain text sorting, Qwen, train <=16, 3k steps, 2.1h; window 1 line x 9 chars): 16/32: 16/16,
  64/128: 8/8, 0 wrong chars. qtextlcs (window 1 line x 14 chars, 2.4h): same, 0 wrong. 128: sort 82,689 chars (60x
  longest training text 1,377), LCS 88,502 (47x of 1,892). queue6: eval-only at 256 (329k / 342k chars).
- 07:58 qtextsort_eval / qtextlcs_eval (256, 8 each): 8/8, 0 wrong (329,217 chars = 239x; 342,076 = 181x).
  systolic/llm/qwen_sys.py: q/k/v bias optional (Llama-style). queue7: stextL = SmolLM2-360M (Llama arch, other
  tokenizer/pretraining) plain-text mult, 10k steps, then stextstd (std, 3k). stextL startup window-vs-dense 0.60
  (Qwen 0.08-0.13): check predictions agree with diag_text after training.
- 08:10 Token formula corrected ((m+2)(n+2) -> nm+2n+3m+1), 252,501 -> 251,501 predicted. stextL NaN by step 250: SmolLM2 down_proj outputs 1.8e4-3.7e4 -> fp16 overflow. Fix: qwen_text down
  projection on up/64, output x64 (exact; qtext_check2 reproduces 20: 16/16, 50: 11/16 w/ 5 wrong). systolic/train.py ROPE=1d|none.
  queue8: qtext_check2, stextL (10k), win1d, winnope, winqown (exact window + one ingredient removed), stextstd.
- 08:40 systolic/train.py ARCH=mlp: LocalMLP (no attention; earlier tokens at the 15 window offsets around the target, embedded,
  concatenated + next type -> 3-layer MLP hid 640, 3.2M). gather tested vs brute force (scratchpad/test_mlp_gather.py).
  queue8 appended: mlpwin, then bigger test sets: loc1L K=100 at 500, K=20 at 1000; div1/lcs2/sort1 K=30 at 512, add1 K=30 at 500.
- 11:57 stextL (SmolLM2-360M plain text mult, 10k steps, 3.5h): 10/15/20/30: 16/16; 50: 15/16 (1 wrong char); 100: 6/8
  (2 wrong / 413k); 200: 2/8 (6 / 1.63M) -> eps ~4e-6 flat. diag queued at end.
- 13:06 single-ingredient ablations (exact window kept, 4k): win1d (1D rotary): exact 10, 0 at 15..100 (loss 7e-5);
  winnope (no PE): 6/16 at 10, 0 beyond; winqown (own-position queries): 0 at 10 (loss 0.09).
- 14:43 queue8 done. stextstd (SmolLM2 std): 10 exact, 0 at 15/20/30 (2567/6033/19388 wrong chars). mlpwin (MLP on
  window tokens, no attention, 4k): exact 10..100, 200: 3/4 -> locality, not attention, generalizes.
  Big evals: loc1L 500 K=100: 99/100 (1 wrong of 25.15M); div1/lcs2/sort1 512 K=30, add1 500 K=30: all exact, 0 wrong.
  diag_stextL: window = dense (0 wrong both at 20, max diff 0.11). big_loc1L_e (1000, K=20) OOM: evalgrid embedding sum
  peaked ~4 GB -> in-place sum, in-place residual (nl2 at 100 reproduces 30 wrong). 1000x1000 K=20: 20/20, 0 wrong of 20.06M.
  loc1L total: 1 wrong / 48.4M predicted.
- 15:20 Next: ONE model + ONE generic window on all 5 tasks. Prop 1 cone corrected (queries at successor position -> cone
  via successor map N(k); labelled-graph cone, no raster assumption). Depth comparison at equal steps (4 layers 4k: 6e-7).
  systolic/tasks/multi.py: 5 tasks, prefixed types, WINDOW (2,2), one task per batch in turn. queue9: loc1Ls2 (seed 2,
  16k) + big evals. queue10 (waits for queue9): joint (TASK=multi BS=48 30k steps) + evalgrid per task
  (logs/grid_joint_<task>.log), then steep6, steep10 (LOCAL=4).
- 16:30 Oct 15 loc1Ls2 (seed 2, 16k steps): exact 10..100 dense; grid 100/100 at 20/50/100, 20/20 at 200, 99/100 at 500, 16/20 at 1000; 5 wrong of 47.4M, one per failed instance.
- joint (BS=48) OOMed in backward at step 0; queue10 fell through to steep6/steep10. Appended a BS=32 retry + per-task evals to queue10.
- 16:40 Appended 2 extra seeds x {full, loc0, win1d, band} to queue10.
- 17:30 steep6: exact 10..75 (dense); steep10: exact except 15/16 at 50. A steep fixed penalty works, a learned one does not. joint BS=32 running (OOM warnings, non-fatal so far; ~110 s / 500 steps).
- 19:52 joint (one model, one 5x5 window, all 5 tasks; BS=32, 30k steps, 2 h): add exact 10/10 at 20..500; sort/lcs/div exact 10/10 at 32..512 (0 wrong of 3.1M/3.5M/3.6M/7.0M); mul 20/20 at 20,50; 19/20 at 100,200; 15/20 at 500; 3/5 at 1000; 9 wrong of 11.1M, one per failed instance (8e-7).
- 20:05 division tests degenerate (instance_fixed draws both operands with a leading 1, so n=m gives a 1-bit quotient) -> queue11 evals 512x{32,128,256,384}. New baselines in systolic/train.py: POSABS=P (2D position coupling: learned abs row/col embeddings of own + target position, random offsets, ROPE=none, LOCAL=0) and SSMAX=1 (q scaled by s_h log #keys). queue10 killed after abl_full_s1 (its child kept running); queue11 = divq evals, pc2d, ssmax, remaining ablation seeds, qtextstdL (std at 10k steps).
- 20:40 divq: div1 and div1s1 exact 30/30 at 512x{32,128,256,384} (0 wrong of 24.7M each); joint exact at 512x{32,128,256} so far. systolic/analysis/mech.py (gradient share by offset) written; CPU check at 20 digits: share by |dcol| 0.23/0.64/0.077/0.026/0.0037/0.001/1.2e-4/1.7e-5/1e-6, 2% at >=11 (row-wrap successors). Queued at 10/50 digits for loc1L, loc1, loc0.
- 21:35 pc2d (2D position coupling, abs emb + random offsets, no window): 13/16 @10, 3/16 @15, 0 from 20. ssmax (no window, log-n scaled queries): 16/16 @10, 0 from 15. Dilution alone ruled out: SSMax fails, steep penalty works.
- 21:50 systolic/tasks/mulrc.py: ripple-carry schoolbook layout (window 1x1 radii, carry <=9, no final row); self-check passes. Queued 8k steps + evalgrid 100/200/500 before qtextstdL.
- 22:25 abl seed1: full exact 10-100; loc0, win1d fail from 15 (replicate seed 0).
- 22:35 systolic/llm/qwen_text.py WIN1D=1 (2D window mask, Qwen's 1D rotary at own index) queued as qtextwin1d (3k steps) before qtextstdL.
- 00:10 Oct 16 seeds done: full 3/3 exact 10-100; loc0, win1d 3/3 fail from 15; band 3/3 fail from 20 (16/12/10 of 16 at 15). systolic/report/table_seeds.py -> seeds.tex. mech loc1L@10: share by |dcol| 0.24/0.61/0.072/0.021/0.003/8e-4/..; >=11 3.4% (row-wrap).
- 00:30 mech at 50 digits: loc1 / loc1L 95-96% of grad within |dc|<=2, 3-4e-5 at 7-10 cols, 1.3% >=11 (row wrap); loc0: 40% within 2, 56% >=7 cols, 75% >=2 rows. Now: mulrc training.
- 00:55 mulrc (ripple-carry schoolbook, 8k steps): dense exact 10..100; grid 10/10 @100, 10/10 @200, 9/10 @500 (5 wrong of 2.5M, one instance).
- 01:20 The window has slack (3x5 has 1 col slack; deps |dc|<=1). Queued: pc2dL, loc0L (16k), loc1t{3,4,7} (8k) + grids, qtextL_eval20.
- 01:50 qtextwin1d (Qwen, 2D window + own 1D RoPE, 3k): exact @10, 0 @15-50 (471..33507 wrong chars). Now qtextstdL (std 10k, ~3.5 h).
- 05:10 qtextstdL (std 10k, LR 1e-3) DIVERGED: loss 0.011 @1k, 0.74 @2k, 0.52 @10k; 0/16 even @10. Not a usable baseline (the 3k run reached 1e-5 because its LR decays faster). Appended qtextstdL3 (LR 3e-4) to queue11. systolic/evaldense.py (dense re-eval, K instances, wrong tokens; CPU-checked) + queued K=20 at 75/100 for loc1, abl_full_s1/s2, steep6, steep10.
- 06:20 pc2dL (2D position coupling, 16k steps = main model's budget): fits (16/16 @10, loss ~0) and gets 8/16 @15, 4/16 @20, 0 from 30 (4k: 13/3/0). Equal budget helps a little, still fails past 2x.
- 07:50 loc0L (no window, 16k): 16/16 @10, 0 from 15. No-window fails also at 16k; pc2d 16/8/4/0 at 10-30 after 16k.
- 09:10 loc1t3/t4/t7 (8k steps, train 1..t digits) + grid K=20: t3 fits (loss 1e-5) but 3/16 @5, 0 from 10 (eps ~0.17 @100/200); t4 exact 5-20, 11/16 @50, 2/20 @100, 0/20 @200, eps 2.8e-4 at BOTH 100 and 200 (flat); t7 exact through 200, 0 wrong of 1.0M. Interpretation: X cols 0..n, 3x5 window around col c is edge-free iff 2<=c<=n-2 -> needs n>=4.
- 08:55 qtextL_eval20: Qwen 10k recipe 20/20 @100 and @200, 0 wrong chars (4.1M at 200). Now qtextstdL3 (std, LR 3e-4, 10k), then dense20 evals.
- 09:45 Code: NOTYPE=1 (systolic/train.py, systolic/evalgrid.py; CPU-checked predicted-token counts), systolic/llm/qwen_text.py NOWIN=1. queue12: notype (+grid), sort/add/lcs/div no-window at main budgets, qtextnowin.
- 10:20 systolic/tasks/mul1d.py: both operands in row 0 (b MSB-first at cols -3-k, then a), B copies shift down a shrinking triangle at (-1,-1), m(m+1)/2 extra tokens; self-check + CPU smoke test pass. queue12 reordered: notype, mul1d (8k) + grid 100/200/500, qtextnowin, then sort/add/lcs/div no-window.
- 12:30 queue11 done. qtextstdL3 (Qwen std, LR 3e-4, 10k): 16/16 @10, 0 @15/20/30 (915..17792 wrong chars). dense20 (K=20): loc1, abl_full_s1/s2 20/20 @75 and @100, 0 wrong of 0.97M; steep6 20/20 @75, steep10 19/20 @75 (1 wrong token of 117k); both OOM @100 dense. table_mult/table_seeds read logs/dense20_*.
- 12:45 systolic/evalgrid.py: LOCAL=3/4 add the distance penalty; WIN=4,8 drops keys >= 5 rows / 9 cols (>= 30 nats at 6). CPU: whole-grid window == dense (1e-6). queue13 (after queue12): softcmp (dense vs truncated @50), grid steep6/10 @75/100/200 K=20; systolic/llm/text_small.py (from-scratch 3.2M on qwen_text characters, no types/fields/next-type; window==dense 1e-6 on CPU) 8k steps BS 64; systolic/tasks/b2d.py (binary->decimal, generic space-time layout of a linear systolic array; self-check) small model WIN=1,2 (multiplication's window) 8k + grid 128..1000, LOCAL=0 control, Qwen text 3k.
- 12:20 notype (NOTYPE=1, 4k): dense exact 10-100; grid K=20: 20/20 @100, 18/20 @200 (2 wrong of 812k).
- 13:25 mul1d (both operands in prompt row, 8k; loss spike 0.15 @4000 recovered): dense exact 10-75 (100 OOM dense); grid K=20 20/20 @100/200/500, 0 wrong of 9.1M.
- 14:20 qtextnowin (Qwen 2D pos + target queries, NO window, 3k): 16/16 @10, 0 @15/20/30 (597..15438 wrong chars). Steep via truncated evalgrid (WIN=4,8) K=20: steep6 20/20 @75/100/200, 0 wrong of 1.1M (softcmp @50: 0 argmax changes, max logit diff 2.4e-4); steep10 18/17/7 of 20 @75/100/200 (2/3/22 wrong) but softcmp max logit diff 0.95 (0 argmax changes) -> queued WIN=8,16 check (queue14). table_mult: grid overrides dense only with more instances. textsmall OOM at BS 64 (dense attn over 787 chars) -> ACC=4 grad accumulation, re-queued in queue14 (after queue13) with the 4 loc0 ablations (moved).
- 15:20 systolic/tasks/b2d.py (binary->decimal, generic space-time layout of a linear systolic array, multiplication's window WIN=1,2, 8k steps on 1-12 bits): dense exact 12-64; grid 10/10 @128/256, 3/3 @512/1000 bits (0 wrong of 4.6M; 1000 bits = 83x). Queued K=20 @512/1000 in queue14.
- 16:05 b2d_loc0 (no window, 8k): exact @12, 0 @16-64 (loss 0).
- 17:30 qtext_b2d (Qwen, b2d text, multiplication's text window, 3k steps, 72 min): 16/16 @12/16/32, 6/16 @64, 0/8 @128/256; eps 2.4e-5, 1.1e-4, 1.0e-4 (flat 128-256). Queued qtext_b2dL (10k) in queue14 before the loc0 ablations.

## 22:20 mul1d_notype (one-row prompt + NOTYPE=1, 8k steps)

Exact 10-75 (dense), grid K=20: 100 20/20, 200 20/20, 500 13/20 (7 wrong of 7.5M).

- 22:30 b2d K=20: 20/20 @512, 20/20 @1000 bits (0 wrong of 26.1M predicted incl. 128/256). softcmp steep10 WIN=8,16: diff 3e-5 vs dense (WIN=4,8 had 0.95; grid_steep10 @75 gave 18/20 vs dense 19/20) -> re-eval steep10 75/100/200 with WIN=8,16 inserted in queue14 (evalgrid now reads CHUNK). Added b2d stress cases (2^1000-1, 2^999, 10^301-1, alternating) to systolic/analysis/stress.py, queued.
- 00:10 systolic/tasks/loops.py: layout compiler from loop code. Tracer runs a doubly nested loop (T.outer/T.inner, arrays, scalars T.c); point (j,i) -> cell (j+1,i) (execution order = raster order); inputs pipelined (broadcast elimination; chain offset uniform per array; first reader one chain step back, default (0,1)); diagonal (-1,-1) copy conveyor from prompt row 0 if needed. Self-check passes for mul (schoolbook ripple carry), b2d (Horner), d2b (repeated halving, NEW task); all window (1,1). mul compiles to ~mul1d (15,350 tokens at 100x100). Queued in queue14 after stress_b2d: loops_mul/d2b/b2d 8k steps + grid evals (b2d to 512, d2b to 400: tracer RAM ~1.5 KB/token).
- 00:35 textsmall (from-scratch 3.2M on qwen_text characters, no types/fields, BS64 ACC4, 8k steps, 1.9 h): exact 16/16 at 10-50, 8/8 at 100 and 200, 0 wrong chars (2.04M at 100+200). b2d stress 4/4 exact (1M tokens each). steep10 WIN=8,16: same counts as WIN=4,8 (18/20 @75, 17 @100, 7 @200)
- 01:00 systolic/tasks/loops.py: compile plan (inputs, pipelined set, chain steps) fixed from a 4x4 instance (n=1 edge cases). Added bsort (bubble sort, running max carried right): window (1,1). Queued loops_bsort after loops_b2d; loops_d2b_loc0 (no window) at queue end. loops_mul at step 3000: em20 = 1.
- 01:50 loops_mul (compiled schoolbook, window 3x3, 8k steps): dense exact 10-75 (16/16, 4/4 at 75); grid K=20: 100 20/20, 200 19/20 (1 wrong of 1.2M), 500 13/20 (8 wrong of 7.5M). loops_d2b OOM at step 0 (BS128, ~420 tokens) -> requeued BS=48 STEPS=12000 after bsort (also loops_d2b_loc0).
- 02:20 systolic/analysis/coverage.py: window shapes (types at window offsets) per training instance. Interior shape = 93% of tokens at L=100. Interior exposure (8k steps x 128): t3 0 (fail), t4 0.36M (eps 2.8e-4), t5 1.22M (eps ~5e-6), t7 4.4M (0), t10 12.5M. t4 misses one shape (first-row interior, 0.93% of tokens) but its errors scale like the bulk (57 @100 -> 229 @200 = 4x). systolic/tasks/data_q.py: n=4 w.p. Q. Queued exposure test: q4_{0.5,0.8,1.0} (exposure 0.76M/1.23M/1.55M), loc1t4L (26.8k steps = 1.22M), error-position dumps (evalgrid ERRS=1) for t4, t5. Prediction if exposure sets eps: q4_0.8 and loc1t4L ~ t5's eps.
- 02:55 loops_b2d (compiled Horner, 3x3 window, 8k steps): dense exact 12-64; grid 10/10 at 128, 256, 512 bits, 0 wrong of 5.17M.
- 03:20 systolic/analysis/coverage.py CONTENT=1 (type + field values at window offsets, hashed): at L=100, 99.85% of test tokens have a content config unseen in 5k training instances (1-10 digits), 98.9% unseen in 100k (3.9M distinct configs, still growing ~linearly). Model is exact there -> not a lookup table over window contents; coverage that matters is at shape (type) level (38 shapes).
- 04:10 exposure results: q4_0.5 (0.76M) eps 1.6/1.9/1.9e-4 at 100/200/500; q4_0.8 (1.23M) eps 3.4/3.7/4.4e-5. Monotone in exposure within 1-4 family, but at equal exposure 1-5 uniform (1.22M, ~5e-6) is 8x better -> exposure alone does not set eps. Likely confound: at n=4 the interior window's (-1,+2) cell is always column n = padding (a=S=C=0) -> constant offset in training. Queued loc1t4w11 (WIN=1,1: 3x3 window covers all systolic/tasks/data.py dependencies, excludes +2) after loc1t4L.
- 06:10 q4_1.0 (all n=4): eps 6.3/6.9/7.9e-5 at 100/200/500 (worse than q0.8); loc1t4L (uniform 1-4, 26.8k steps, interior exposure ~1.2M = t5's): eps 1.8e-4 flat. => exposure does NOT set eps (t5 at same exposure ~5e-6).
- 06:10 value-support diagnostic (systolic/analysis/coverage.py, outside_support_test_share: share of L=100 test tokens whose window shows, at some offset, a field value never seen at that offset for that window type-shape in training). Computed from layouts only, before training:
  WIN 1,2: t3 0.974, t4 0.936, t5 0.119, t6 0.0, t7 0.0   (observed eps: t3 fails, t4 2.8e-4, t5 ~5e-6, t7 0)
  WIN 1,1: t2 0.976, t3 0.130, t4 0.0, t5 0.0
  `q4_*` (any Q, max 4): 0.94 (same support as t4) -> eps 3e-5..2e-4, noisy, not exposure-ordered.
  PRE-REGISTERED PREDICTIONS (before results): loc1t4w11 (0.0) -> exact / eps ~0 at 100-500; loc1t3w11 (0.13) -> small nonzero eps; loc1t6 (0.0, WIN 1,2) -> exact. Queued loc1t3w11, loc1t6 before loops_bsort.
  Cross-task L* (first TRAIN_MAX with outside_support 0, N=4000): add 4 (t3 .43), sortt 5, lcs 8, div 6, b2d >10 (12 is 0; slow tail), mul1d 7, mulrc 4 (t3 .0017), loops mul 6, loops b2d >10, loops bsort 8, loops d2b 4 (t3 .35). Every exact run in the paper has 0. PREDICTION: add1t4 exact @100-500, add1t3 errors. Queued both before loops_bsort.
- 06:25 PREDICTION FAILED: loc1t4w11 (WIN 1,1, train 1-4, sigma=0) eps 7.5e-4/8.8e-4/9.0e-4 at 100/200/500, 0/20 each (worse than 3x5's 2.8e-4). Marginal value support (sigma) is not sufficient; padding-column hypothesis wrong. Within train-max-4 family eps spans 3e-5..9e-4 over 6 variants (distribution, steps, window) -> seed/variant noise dominates there. Next: joint coverage of the rule's actual input tuple (a_{i-1},a_i,a_{i+1},S_i,C_i,S_{i+1},C_{i+1},b), with real sample counts.
- 06:50 joint coverage of mult's rule input (a_{i-1},a_i,a_{i+1},S_i,C_i,S_{i+1},C_{i+1},b) at real sample counts (1.02M instances): unseen share of test tokens at 100 (500): t4 0.79 (0.81), t5 0.61 (0.64), t7 0.29 (0.31), t10 0.08 (0.08). t7 is exact (0 of 1M) with 29% of test tokens reading an input combination training never produced -> computes, not recalls. Joint coverage doesn't explain t4 either (t4L had more samples, eps barely moved).
  New framing: eps falls ~geometrically with training range (t3 1.7e-1, t4 2.8e-4, t5 4e-6, t10 2e-8); interventions at fixed range (steps, skew, window) move eps <~1 order. Exact at n needs eps*n^2 << 1 -> reachable length ~ eps^-1/2 grows ~exponentially with training range. Queued loc1t6 grid +1000, loc1t7 at 500/1000, loc1t5 at 1000 to fill the curve.
- 08:30 PREDICTIONS (06:10) scored: loc1t4w11 sigma=0 -> eps 8.9e-4 (FAILED, predicted exact); loc1t3w11 sigma=.13 -> eps 0.075 (FAILED, predicted small); loc1t6 sigma=0 -> eps 9.6e-7 (not exact; FAILED as 'exact'). sigma is at most a necessary condition (consistent with LCS decimal-counter story), not predictive.
  eps vs training range (8k steps, pooled 100-1000): t3 0.18, t4 2.8e-4, t5 4.9e-6 (129/26.1M), t6 9.6e-7 (25/26.1M), t7 2.3e-7 (6/26.1M); t10 16k two seeds 6/95M. Exact@1000: t5 0/20, t6 7/20, t7 15/20 (independence predicts 0.41, 0.78).
  Joint rule-input unseen share at 100 digits: t3 .93, t4 .79, t5 .61, t6 .44, t7 .29, t10 .08.
- 08:50 more null results for 'what sets eps at fixed range': joint coverage (t4L unseen .60 ~ t5 .61, eps 36x) and column-sum shift (TV vs 100-digit: t4 .41, q.5 .37, q.8 .33, q1.0 .32, t5 .35, t7 .28, t10 .21; q1.0 closer than t5 yet 15x eps). Conclusion: the span of the range, not exposure/coverage/shift. Scripts: systolic/analysis/shift.py, systolic/analysis/deps.py.
- 08:20 t10 at 16k-step sample count (2.05M instances): unseen 0.032 -> table row 1-10 (16k) 0.03.
- 08:30 add1t4 (2-4 operands, 1-4 digits, 8k steps): 10/10 @100x100, 10/10 @200x200 (0 wrong of 0.5M), 2/10 @500 (13 wrong of 2.5M, 5e-6). add1t3: fails (1.7e-2; 10-digit em .31). sigma prediction for add (t4 sigma 0 -> exact) held to 200, not 500; same 3->4 transition as mult.
- 08:35 errs: t4 errors 279/286 interior X, t5 24/24 interior X.
- 10:06 loops_bsort (compiled bubble sort, 3x3, train 1-16, 8k steps, 96 min): dense exact 16-64; grid 10/10 @128/256/512, 0 wrong of 3.45M.
- 10:20 queue reordered after loops_d2b grid: loops_b2d_loc0 (new, compiled b2d no window), sort/add/lcs/div_loc0, loops_d2b_loc0, then qtext_b2dL last.
- 11:40 loops_d2b (compiled decimal-to-binary, 1-10 digits, 3x3 window, 12k steps bs48): 10/10 exact at 50/100/200/400 digits, 0 wrong of 7.1M predicted. All four compiled loops generalize.
- 12:55 loops_b2d_loc0 (compiled b2d, no window): exact at 12, 0/16 at 16..64 (windowed: 16/16 everywhere). Same as hand b2d_loc0.
- 14:52 sort_loc0: 16/16 at 16, 0/16 at 24..64. add_loc0: exact at 10, 0 at 20/30/50. No-window fails just past training on every task so far.
- 16:40 lcs_loc0: 16/16 at 16, 0 at 20/30/50. div_loc0 OOM at BS=48 (dense attention, backward); reinserted before qtext as BS=24 STEPS=24000 (same examples), expandable_segments.
- 17:30 hand b2d tokens 30M -> 26M (k=3 instances at 512/1000 are the first 3 of k=20; distinct = 26.1M). Saved logs/deps.log; regenerating logs/shift.log, logs/coverage.log.
- 17:40 regenerated logs/shift.log (q1.0 TV .317, t5 .353: matches) and logs/coverage.log: exposure 1-4@8k = 379,443, 1-5 1.20M, `1-4@26.8k` 1.27M, interior 93%.
- 17:25 New systolic/report/table_eps.py: per-length per-token error with 95% Poisson intervals (one-sided 95% bounds 0.05^(1/k), eps < 3/N).
- 17:30 Compiler guarantee: programs whose written values are functions of values read (no loop-index arithmetic; true for mul/b2d/d2b/bsort, checked in systolic/tasks/loops.py) compile to systolic scratchpads over a finite alphabet -> Prop 2 gives a 1-layer transformer exact at every length.
- 17:31 systolic/report/table_mult.py marks the rows that do not fit 10-digit training (no PE 38, own-position queries 0, 2D coupling 81).
- 17:33 appended qtextL_eval300 (K=8) and qtextL_eval400 (K=4) to queue14 (inference only; Qwen exact 20/20 @200 so far).
- 17:35 systolic/llm/qwen_text.py: stream() evaluator (line by line, all layers per line, k/v cache of last WR+1 lines; memory linear in a line) + STREAM=1 env; self-check stream vs window at 30 digits (max diff < 0.1, same argmax) before eval. Queue tail: qtextL_eval300 (window, K=8), qtextL_eval500 + qtextL_eval1000 (STREAM, K=4).
- 17:37 stream() verified on CPU (GPU hidden) with a random 2-layer stand-in at Qwen dims: max |stream - window| = 0 for n=6,9 and chunk 5/37/2048; mutation (cache 1 line) fails loudly. Test in scratchpad/test_stream.py; GPU self-check stays in systolic/llm/qwen_text.py.
- 22:55 loops_d2b_loc0: exact at 10, 0 at 15/20/30. div_loc0 (BS24, 24k steps): 16/16 at 16, 0 at 24/32/48.
- 00:35 (10-18) qtext_b2dL (Qwen b2d text, 10k steps, 4.0 h): 16/16 @16/32, 8/8 @64/128, 6/8 @256 (2 wrong chars in 2.6M; 3k-step run had 263). Next: qtextL_eval300 (window), eval500/1000 (STREAM).
- 01:40 (10-18) Qwen qtextL (10k) long evals: 7/8 @300 (1 wrong / 3.64M, window), 2/4 @500 (2 / 5.03M), 3/4 @1000 (3 / 20.06M) with STREAM=1 (queue15; queue14's 500/1000 died on my stream self-check, dmax 0.14 > 0.1, same argmax; tolerance now 0.25). eps ~2e-7 flat 300-1000. GPU idle.
- 01:45 systolic/llm/qwen_text.py SEED env (training seed; test instances stay 1000+n). queue16: qtextL_s1 (seed 1, 10k steps, K=20 at 10/20/50/100/200), ~3.5 h.
- 05:10 systolic/analysis/stencil.py (no model): smallest box (by area) in which every predicted field is a function of earlier tokens' (offset, field) values on training-length instances (floating forward selection, pair look-ahead for equality tests, zero conflicts). All 10 layouts: mult 3x3 (designed 3x5), add 5x3 (=), div 3x3 (3x5), lcs 3x3 (3x5), sortt 3x3 (=), b2d 3x3 (=), loops mul/b2d/d2b/bsort 3x3 (= compiler). Chosen inputs = textbook (LCS dh: left dv, up dh, a_i, b_j). logs/stencil.log. queue17: train 3x3 versions of mult (4k), lcs, div + grids.
- 05:40 qtextL_s1 (Qwen seed 1, 10k, 3.1 h): 20/20 @10/20/50/100/200, 0 wrong. queue17 running loc1w11.
- 05:25 loc1w11 (mult, 3x3 window from data, 4k steps): dense exact to 50, 3/4 @75, 4/4 @100; grid K=20: 20/20 @100, 13/20 @200 (9/812k = 1.1e-5), 1/20 @500 (59/5.03M = 1.2e-5). Flat eps but ~10x the 3x5 4k model (~1e-6); 5x9 is 30x worse -> U-shape (3x5 best; 1-3 range had 3x3 better, 1-4 worse; single seeds). Reading: counting finds a sufficient window, not the most accurate. queue17 now lcs2w11.
- 06:45 lcs2w11 (LCS, 3x3 from data, 12k x 64): dense exact to 100; grid 10/10 @64/128/256/512, 0 wrong among 3.57M (= designed 3x5). div1w11 OOM at BS 48 -> queue18: BS 24 x 24k steps + expandable_segments, grids 64..512 and 512xN.
- 06:50 Stopped at user request (laptop too loud): killed queue18 / div1w11 (3x3 division) at its start; not rerun. Division 3x3 untrained. Rerun: scripts/queues/queue18.sh.
- 07:00 3x3 training results: LCS exact to 512, 0/3.6M; mult 4k flat 1.2e-5 vs ours 1 wrong / 1.8M; counting finds a window that suffices, a spare column can lower the error; division not retrained. GPU off at user request.
- 07:40 Related-work check (web): stencil = CA neighbourhood identification (Yang & Billings 2000 TSMC-A; Billings & Yang 2003 TSMC-B; also Zhao & Billings MI criterion). Length complexity: Chen/Ma/Li 2025 (MCI, DFA 2n-2), Izzo/Nichani/Lee 2025, Yang et al. 2026 (none computable for C-RASP; exponential for fixed-precision). No prior found for: DRO/pattern reweighting for length gen (closest: CEDC Dec 2025 verifier-found failures), certifying a trained transformer at all lengths (closest: regular model checking of arbitrary-size CA), CHL <-> transformers (Franklin & Garzon 1989 NN analog).
- 07:55 Certification C2 (docs/CERTIFY.md): systolic/certify/patterns.cpp (C++). LCS 3x3, 1-layer pattern = (prev token, next type, 8 earlier neighbours). Observed universe 2,934 (exhaustive n,m<=10 saturates; 200k random <=16 same; 32..512 nothing new; 0 conflicts). Sound superset by free-boundary regions 3,324 (0 conflicts, contains all observed; ~370 extras = row-start prev token, globally constrained). results/lcs_patterns.bin for the C4 check. Next: C3 (1-layer LCS 3x3 training, GPU).
- 15:05 Looped transformer on LCS (systolic/certify/looped.py, CPU): 3x3 local-attention block looped over the grid, discrete write-once state, anti-diagonal wavefront (n+m-1 loops vs n*m tokens). 14k params, 56 s CPU training on <=10: exact to 256x256 (511 loops), stable for 2x loops. systolic/certify/certify_looped.py: sound superset 3,132 neighbourhoods (wavefront + rule on free cut values; contains all 2,089 observed), all right, min margin 2.53 -> certified exact at every size. Cleaner than the AR certificate (no positions, no row-start token). Re-predicting variant exact to 256 but universe open (14.8k, +3.1k at 64). Latent / noisy / outcome-only variants running (logs/looped.log).
- 15:45 Looped continuous-state variants all fail past training size: latent (step loss each loop) 4/16 @16, 0/8 @32, 49% cells wrong @64; noisy 5/16 @16, 0/8 @32; outcome-only 7/16 @16, 0/8 @32.
- 2026-10-18: `docs/rules.ml` (was `rules.ml`), the scratchpads as one automaton (a row built from the cell to its left and the three above) plus a few-line rule per task (carry-save multiplication, LCS, odd-even sort, binary-to-decimal, ...), written to state the whole method in as few lines as possible. Each rule was checked exact on 20,000 random instances, and a deliberately broken rule was confirmed to fail the check. Run: `ocaml docs/rules.ml`.
- 18:30 (10-19) Certificate C3/C4 on CPU.
  patterns 11 (exhaustive n,m<=11): 2,934 saturates at 10 (no new pattern at 11); all in the 3,324 superset; bin unchanged.
  systolic/evalgrid.py REL=1: keys rotated by their offset from the target (slot s of nbr = OFFS[s]), query unrotated = the same scores
  with no absolute position in the arithmetic (C1b by construction); matches REL=0 to 7e-7 in the logits. systolic/certify/certify_ar.py: shows
  a one-layer NOTYPE model every pattern as a 9-token sequence (present neighbours as keys at their offsets, previous token as
  the query outside the window), reports min logit margin at target positions P (P=0 = relative computation; larger P = fp32
  drift of absolute angles). lcs1l (TASK=lcs NL=1 D=128 NH=8 WIN=1,1 NOTYPE=1, 211k params, BS 64, CPU 6 threads 0.7 s/step):
  loss plateau 0.0134 at steps 500-1000, em10 = em20 = 0 -> same symptom as nl1 on multiplication.
  Diagnosis: the counter rows' column-0 cell K(k,0) has no left neighbour; a one-layer softmax over present keys cannot see an
  EMPTY slot (a head tuned to (0,-1) falls back to another key whose content looks like a real left digit) -> the Prop 2 padding
  assumption. Fix in the layout, not the model: systolic/tasks/lcsz.py = systolic/tasks/lcs.py with a given zero token Z at column 0 of every counter row
  (PROMPT 'BAZ'); every rule input now sits on an occupied slot. systolic/certify/patterns.cpp Z=1 (type 4 given) -> results/lcsz_patterns.bin.
  Running: lcsz1l (same recipe, 8 threads) and lcs1l to the end as the no-padding comparison.
- 18:50 lcsz1l (padded: given Z at column 0 of counter rows; same recipe) step 500: loss 0.0013, em10 = em20 = 1.0. lcs1l (no
  padding) still at loss 0.0137, em10 = 0 at step 1500 -> stopped (comparison at equal steps is enough). patterns Z=1 (exhaustive <= 10): 2,884 observed
  (saturates at 10), superset 3,268 (384 region-only), 0 conflicts, all observed in it; long instances 32..512 add nothing.
- 20:30 lcsz1l done (8k steps, 5851 s CPU): loss 1e-5, dense exact 16/24/32/48 (16 each) + 64 (4). evalgrid REL=1 (keys rotated by
  offset, no absolute position) 10/10 at 64/128/256/512, 0 wrong of 3.57M; REL=0 same at 64..256. Certificate (systolic/certify/certify_ar.py, now
  also prints max |margin32 - margin64|): right on all 3,268 patterns, min margin 2.385 (K; X 9.05), fp64 = fp32 at P=0; fp32
  drift of absolute angles 2.5e-4 at P=1e4, 1.4e-2 at 1e6 -> certified exact at every length (logs/certify_lcsz1l.log).
  docs/CERTIFY.md C3a/C4a/C6 done. Running: Z=1 patterns 11 (logs/patternsz11.log) for 'none new at 11'.
- 20:45 Z=1 patterns 11: 2,884 at 10 and 11 -> saturated (unpadded saturated at 10 too); superset 3,268 unchanged. Region-only: 384 = 372 table-row starts + 12 counter-row starts (checked from the bin). Certificate re-run on the rewritten bin: unchanged. Done: CERTIFY C3/C4/C6.
- 06:45 (11-01) div1w11b (scripts/queues/queue19.sh): division with the 3x3 window systolic/analysis/stencil.py reads off the data, the run
  queue17/18 never made. Recipe of div1 (TASK=div WIN=1,1 LOCAL=1 TRAIN_MAX=16 BS=48) at 4500 steps instead of 12k (38% of
  the examples, to fit a 45-min GPU slot; 37.5 min). Dense exact at 16/24/32/48 (16 each); grid 10/10 at 64, 128, 256, 512
  bits (0 wrong of 6,982,400 predicted fields); 30/30 at 512 x 32, 128, 256, 384 (0 wrong of 24,698,880). = div1's
  numbers with the 3x5 window. So trained with the 3x3 window (4500
  steps), division is exact on every test instance, 0 wrong among 31.7 million fields, as with ours. The 3x3 box holds
  every key the rule reads: (-1,0), (0,-1) (the dividend bit at column 0), the diagonal (-1,-1) and (0,+1). Context:
  a separate outer-learner window search dropped (0,-1), not the diagonal (all its errors were column-0 A cells); with a per-cell
  credit it keeps exactly (-1,0), (0,-1) and a fresh model on those 2 keys is exact to 500 bits (11-01).
- 00:30 (11-05) Prior art found by a local arXiv embedding search (query ideas length_gen x ca_rules; none of these in refs.bib): **2207.02536** (2022, "Transformers discover an elementary calculation system exploiting local attention and grid-like problem representation": universal transformers with local attention + adaptive halting on an external grid memory, multi-digit addition, extrapolates beyond training) = the closest prior work to our mechanism, on addition; must be cited and differentiated (multiplication at 100x, five tasks, the certificate) before submission. Also 2101.04921 (seq2grid: differentiable alignment of the input into a grid for OOD arithmetic) and 2412.01417 (transformers learning elementary cellular automata). Not yet read beyond the abstracts.
