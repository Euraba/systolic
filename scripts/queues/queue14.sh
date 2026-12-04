#!/bin/bash
# after queue13: wider-window check of the 10-nat penalty evaluator; from-scratch text model (re-run: OOM at BS 64); no-window ablations
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
# while kill -0 1098649 2>/dev/null; do sleep 60; done  # waited for the previous queue (PID on the original machine)
TASK=b2d WIN=1,2 TRAIN_MAX=12 K=20 $P -m systolic.evalgrid runs/b2d.pt 512 1000 > logs/grid_b2d_k20.log 2>&1
LOCAL=4 SLOPE=10 WIN=8,16 CHUNK=256 $P -m systolic.analysis.cmp_soft runs/steep10.pt 50 4 >> logs/softcmp.log 2>&1
STEPS=8000 BS=64 ACC=4 EVALS=10,15,20,30,50,100,200 $P -m systolic.llm.text_small textsmall > logs/textsmall.log 2>&1
LOCAL=4 SLOPE=10 WIN=8,16 CHUNK=256 K=20 $P -m systolic.evalgrid runs/steep10.pt 75 100 200 > logs/grid_steep10_w816.log 2>&1
TASK=b2d WIN=1,2 TRAIN_MAX=12 $P -m systolic.analysis.stress runs/b2d.pt > logs/stress_b2d.log 2>&1
# layouts compiled from loop code (loops.py)
PROG=mul TASK=loops STEPS=8000 EVALS=10,15,20,30,50,75 $P -m systolic.train loops_mul > logs/loops_mul.log 2>&1
PROG=mul TASK=loops K=20 $P -m systolic.evalgrid runs/loops_mul.pt 100 200 500 > logs/grid_loops_mul.log 2>&1
PROG=d2b TASK=loops STEPS=8000 EVALS=10,15,20,30 $P -m systolic.train loops_d2b > logs/loops_d2b.log 2>&1
PROG=d2b TASK=loops K=10 $P -m systolic.evalgrid runs/loops_d2b.pt 50 100 200 400 > logs/grid_loops_d2b.log 2>&1
PROG=b2d TASK=loops TRAIN_MAX=12 STEPS=8000 EVALS=12,16,24,32,48,64 $P -m systolic.train loops_b2d > logs/loops_b2d.log 2>&1
PROG=b2d TASK=loops K=10 $P -m systolic.evalgrid runs/loops_b2d.pt 128 256 512 > logs/grid_loops_b2d.log 2>&1
# exposure test (coverage.py): 1-4 digit training skewed to 4 digits (interior-window exposure = 1-5's at Q=0.8); 1-4 uniform, 3.35x steps
for q in 0.5 0.8 1.0; do TASK=data_q Q=$q QN=4 TRAIN_MAX=4 LOCAL=1 STEPS=8000 EVALS=5,10,20,50 $P -m systolic.train q4_$q > logs/q4_$q.log 2>&1; TASK=data_q Q=$q QN=4 K=20 $P -m systolic.evalgrid runs/q4_$q.pt 100 200 500 > logs/grid_q4_$q.log 2>&1; done
LOCAL=1 TRAIN_MAX=4 STEPS=26800 EVALS=5,10,20,50 $P -m systolic.train loc1t4L > logs/loc1t4L.log 2>&1
LOCAL=1 K=20 $P -m systolic.evalgrid runs/loc1t4L.pt 100 200 500 > logs/grid_loc1t4L.log 2>&1
LOCAL=1 WIN=1,1 TRAIN_MAX=4 STEPS=8000 EVALS=5,10,20,50 $P -m systolic.train loc1t4w11 > logs/loc1t4w11.log 2>&1
LOCAL=1 WIN=1,1 K=20 $P -m systolic.evalgrid runs/loc1t4w11.pt 100 200 500 > logs/grid_loc1t4w11.log 2>&1
cp runs/loc1t4.pt runs/errs_t4.pt; cp runs/loc1t5.pt runs/errs_t5.pt
ERRS=1 LOCAL=1 K=20 $P -m systolic.evalgrid runs/errs_t4.pt 100 200 > logs/errs_loc1t4.log 2>&1
ERRS=1 LOCAL=1 K=20 $P -m systolic.evalgrid runs/errs_t5.pt 200 500 > logs/errs_loc1t5.log 2>&1
LOCAL=1 WIN=1,1 TRAIN_MAX=3 STEPS=8000 EVALS=5,10,20,50 $P -m systolic.train loc1t3w11 > logs/loc1t3w11.log 2>&1
LOCAL=1 WIN=1,1 K=20 $P -m systolic.evalgrid runs/loc1t3w11.pt 100 200 500 > logs/grid_loc1t3w11.log 2>&1
LOCAL=1 TRAIN_MAX=6 STEPS=8000 EVALS=5,10,20,50 $P -m systolic.train loc1t6 > logs/loc1t6.log 2>&1
LOCAL=1 K=20 $P -m systolic.evalgrid runs/loc1t6.pt 100 200 500 1000 > logs/grid_loc1t6.log 2>&1
LOCAL=1 K=20 $P -m systolic.evalgrid runs/loc1t7.pt 500 1000 > logs/grid_loc1t7b.log 2>&1
LOCAL=1 K=20 $P -m systolic.evalgrid runs/loc1t5.pt 1000 > logs/grid_loc1t5b.log 2>&1
TASK=add LOCAL=1 TRAIN_MAX=4 BS=96 STEPS=8000 EVALS=5,10,20,50 $P -m systolic.train add1t4 > logs/add1t4.log 2>&1
TASK=add LOCAL=1 K=10 $P -m systolic.evalgrid runs/add1t4.pt 100 200 500 > logs/grid_add1t4.log 2>&1
TASK=add LOCAL=1 TRAIN_MAX=3 BS=96 STEPS=8000 EVALS=5,10,20,50 $P -m systolic.train add1t3 > logs/add1t3.log 2>&1
TASK=add LOCAL=1 K=10 $P -m systolic.evalgrid runs/add1t3.pt 100 200 500 > logs/grid_add1t3.log 2>&1
PROG=bsort TASK=loops TRAIN_MAX=16 STEPS=8000 EVALS=16,24,32,48,64 $P -m systolic.train loops_bsort > logs/loops_bsort.log 2>&1
PROG=bsort TASK=loops K=10 $P -m systolic.evalgrid runs/loops_bsort.pt 128 256 512 > logs/grid_loops_bsort.log 2>&1
PROG=d2b TASK=loops BS=48 STEPS=12000 EVALS=10,15,20,30 $P -m systolic.train loops_d2b > logs/loops_d2b.log 2>&1
PROG=d2b TASK=loops K=10 $P -m systolic.evalgrid runs/loops_d2b.pt 50 100 200 400 > logs/grid_loops_d2b.log 2>&1
PROG=b2d TASK=loops LOCAL=0 TRAIN_MAX=12 STEPS=8000 EVALS=12,16,24,32,48,64 $P -m systolic.train loops_b2d_loc0 > logs/loops_b2d_loc0.log 2>&1
TASK=sortt LOCAL=0 TRAIN_MAX=16 BS=96 STEPS=6000 EVALS=16,24,32,48,64 $P -m systolic.train sort_loc0 > logs/sort_loc0.log 2>&1
TASK=add LOCAL=0 TRAIN_MAX=10 BS=96 STEPS=8000 EVALS=10,20,30,50 $P -m systolic.train add_loc0 > logs/add_loc0.log 2>&1
TASK=lcs LOCAL=0 TRAIN_MAX=16 BS=64 STEPS=12000 EVALS=16,20,30,50 $P -m systolic.train lcs_loc0 > logs/lcs_loc0.log 2>&1
TASK=div LOCAL=0 TRAIN_MAX=16 BS=48 STEPS=12000 EVALS=16,24,32,48 $P -m systolic.train div_loc0 > logs/div_loc0.log 2>&1
PROG=d2b TASK=loops LOCAL=0 BS=48 STEPS=12000 EVALS=10,15,20,30 $P -m systolic.train loops_d2b_loc0 > logs/loops_d2b_loc0.log 2>&1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TASK=div LOCAL=0 TRAIN_MAX=16 BS=24 STEPS=24000 EVALS=16,24,32,48 $P -m systolic.train div_loc0 > logs/div_loc0.log 2>&1
TASK=b2d WIN=1,2 TRAIN_MAX=12 MODE=sys STEPS=10000 EVALS=16,32,64,128,256 $P -m systolic.llm.qwen_text qtext_b2dL > logs/qtext_b2dL.log 2>&1
# Qwen plain-text multiplication (10k recipe) beyond 200 digits, inference only; 500 needs ~4.6 GB for the fp32 residual alone
CKPT=runs/qtextL.pt MODE=sys K=8 EVALS=300 $P -m systolic.llm.qwen_text qtextL_eval300 > logs/qtextL_eval300.log 2>&1
STREAM=1 CKPT=runs/qtextL.pt MODE=sys K=4 EVALS=500 $P -m systolic.llm.qwen_text qtextL_eval500 > logs/qtextL_eval500.log 2>&1
STREAM=1 CKPT=runs/qtextL.pt MODE=sys K=4 EVALS=1000 $P -m systolic.llm.qwen_text qtextL_eval1000 > logs/qtextL_eval1000.log 2>&1
