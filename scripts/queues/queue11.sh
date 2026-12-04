#!/bin/bash
# reviewer 3: non-degenerate division tests, real position-coupling and SSMax baselines, then the rest of the seeds
cd "$(dirname "$0")/../.."
# while kill -0 794070 2>/dev/null; do sleep 30; done  # waited for the previous queue (PID on the original machine)
P=${PYTHON:-python}
TASK=div LOCAL=1 K=30 $P -m systolic.evalgrid runs/div1.pt 512x32 512x128 512x256 512x384 > logs/divq_div1.log 2>&1
TASK=div LOCAL=1 K=30 $P -m systolic.evalgrid runs/div1s1.pt 512x32 512x128 512x256 512x384 > logs/divq_div1s1.log 2>&1
TASK=multi EVAL_TASK=div LOCAL=1 K=30 $P -m systolic.evalgrid runs/joint.pt 512x32 512x128 512x256 512x384 > logs/divq_joint.log 2>&1
POSABS=128 ROPE=none LOCAL=0 STEPS=4000 $P -m systolic.train pc2d > logs/pc2d.log 2>&1
SSMAX=1 LOCAL=0 STEPS=4000 $P -m systolic.train ssmax > logs/ssmax.log 2>&1
SEED=1 LOCAL=0 STEPS=4000 $P -m systolic.train abl_loc0_s1 > logs/abl_loc0_s1.log 2>&1
SEED=1 LOCAL=1 ROPE=1d STEPS=4000 $P -m systolic.train abl_win1d_s1 > logs/abl_win1d_s1.log 2>&1
SEED=1 LOCAL=2 STEPS=4000 $P -m systolic.train abl_band_s1 > logs/abl_band_s1.log 2>&1
SEED=2 LOCAL=1 STEPS=4000 $P -m systolic.train abl_full_s2 > logs/abl_full_s2.log 2>&1
SEED=2 LOCAL=0 STEPS=4000 $P -m systolic.train abl_loc0_s2 > logs/abl_loc0_s2.log 2>&1
SEED=2 LOCAL=1 ROPE=1d STEPS=4000 $P -m systolic.train abl_win1d_s2 > logs/abl_win1d_s2.log 2>&1
SEED=2 LOCAL=2 STEPS=4000 $P -m systolic.train abl_band_s2 > logs/abl_band_s2.log 2>&1
# reviewer 3: where the trained model looks (gradient share by offset), windowed vs no window
LOCAL=1 P=300 $P -m systolic.analysis.mech runs/loc1L.pt 10 > logs/mech_loc1L_10.log 2>&1
LOCAL=1 P=300 $P -m systolic.analysis.mech runs/loc1L.pt 50 > logs/mech_loc1L_50.log 2>&1
LOCAL=1 P=300 $P -m systolic.analysis.mech runs/loc1.pt 50 > logs/mech_loc1_50.log 2>&1
LOCAL=0 P=300 $P -m systolic.analysis.mech runs/loc0.pt 50 > logs/mech_loc0_50.log 2>&1
# reviewer 3: a different multiplication layout (ripple-carry schoolbook, window 3x3)
TASK=mulrc LOCAL=1 STEPS=8000 $P -m systolic.train mulrc > logs/mulrc.log 2>&1
TASK=mulrc LOCAL=1 K=10 $P -m systolic.evalgrid runs/mulrc.pt 100 200 500 > logs/grid_mulrc.log 2>&1
# reviewer 3: which ingredient matters in the LLM: 2D window with Qwen's own 1D positions
MODE=sys WIN1D=1 STEPS=3000 EVALS=10,15,20,30,50 $P -m systolic.llm.qwen_text qtextwin1d > logs/qtextwin1d.log 2>&1
# reviewer 3: standard fine-tuning at the recipe's 10k steps (was 3k)
MODE=std STEPS=10000 EVALS=10,15,20,30 $P -m systolic.llm.qwen_text qtextstdL > logs/qtextstdL.log 2>&1
# reviewer 4: equal-budget baselines (16k steps, as the headline model): do they fit 10 digits, and then extrapolate?
POSABS=128 ROPE=none LOCAL=0 STEPS=16000 $P -m systolic.train pc2dL > logs/pc2dL.log 2>&1
LOCAL=0 STEPS=16000 $P -m systolic.train loc0L > logs/loc0L.log 2>&1
# reviewer 4: how short can training be? cones (9x17) are wider than every training grid already at 10 digits
for t in 3 4 7; do
  LOCAL=1 TRAIN_MAX=$t STEPS=8000 EVALS=5,10,20,50,100 $P -m systolic.train loc1t$t > logs/loc1t$t.log 2>&1
  LOCAL=1 K=20 $P -m systolic.evalgrid runs/loc1t$t.pt 100 200 > logs/grid_loc1t$t.log 2>&1
done
# reviewer 4: more Qwen test instances at 100 and 200 digits (inference only)
CKPT=runs/qtextL.pt MODE=sys K=20 EVALS=100,200 $P -m systolic.llm.qwen_text qtextL_eval20 > logs/qtextL_eval20.log 2>&1
# qtextstdL diverged at LR 1e-3 (loss 0.01 at step 1k, 0.74 at 2k, never recovered): rerun the 10k-step baseline at LR 3e-4
LR=3e-4 MODE=std STEPS=10000 EVALS=10,15,20,30 $P -m systolic.llm.qwen_text qtextstdL3 > logs/qtextstdL3.log 2>&1
# reviewer 4: 20 test products at 75 and 100 digits for the dense-attention rows that were exact on 4 (wrong tokens too)
LOCAL=1 K=20 $P -m systolic.evaldense runs/loc1.pt 75 100 > logs/dense20_loc1.log 2>&1
LOCAL=1 K=20 SEED=1 $P -m systolic.evaldense runs/abl_full_s1.pt 75 100 > logs/dense20_abl_full_s1.log 2>&1
LOCAL=1 K=20 $P -m systolic.evaldense runs/abl_full_s2.pt 75 100 > logs/dense20_abl_full_s2.log 2>&1
LOCAL=4 SLOPE=6 K=20 $P -m systolic.evaldense runs/steep6.pt 75 100 > logs/dense20_steep6.log 2>&1
LOCAL=4 SLOPE=10 K=20 $P -m systolic.evaldense runs/steep10.pt 75 100 > logs/dense20_steep10.log 2>&1
