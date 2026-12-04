#!/bin/bash
# after queue12: steep-penalty models beyond 75 digits with the truncated-window evaluator (keys beyond 4 rows / 8 cols dropped)
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
# while kill -0 1058676 2>/dev/null; do sleep 60; done  # waited for the previous queue (PID on the original machine)
for s in 6 10; do
  LOCAL=4 SLOPE=$s WIN=4,8 $P -m systolic.analysis.cmp_soft runs/steep$s.pt 50 4 >> logs/softcmp.log 2>&1
  LOCAL=4 SLOPE=$s WIN=4,8 K=20 $P -m systolic.evalgrid runs/steep$s.pt 75 100 200 > logs/grid_steep$s.log 2>&1
done
# from-scratch 3.2M model on the plain-text interface (no types, no fields, no next-type input)
STEPS=8000 BS=64 EVALS=10,15,20,30,50,100,200 $P -m systolic.llm.text_small textsmall > logs/textsmall.log 2>&1
# new algorithm, generic space-time layout (b2d.py), multiplication's window (WIN=1,2) unchanged; trained on 1-12 bits
TASK=b2d WIN=1,2 TRAIN_MAX=12 STEPS=8000 EVALS=12,16,24,32,48,64 $P -m systolic.train b2d > logs/b2d.log 2>&1
TASK=b2d WIN=1,2 TRAIN_MAX=12 $P -m systolic.evalgrid runs/b2d.pt 128 256 512 1000 > logs/grid_b2d.log 2>&1
TASK=b2d WIN=1,2 TRAIN_MAX=12 LOCAL=0 STEPS=8000 EVALS=12,16,24,32,48,64 $P -m systolic.train b2d_loc0 > logs/b2d_loc0.log 2>&1
TASK=b2d WIN=1,2 TRAIN_MAX=12 MODE=sys STEPS=3000 EVALS=12,16,32,64,128,256 $P -m systolic.llm.qwen_text qtext_b2d > logs/qtext_b2d.log 2>&1
# both: operands in one prompt row and no next-type input
NOTYPE=1 TASK=mul1d LOCAL=1 STEPS=8000 EVALS=10,15,20,30,50,75 $P -m systolic.train mul1d_notype > logs/mul1d_notype.log 2>&1
NOTYPE=1 TASK=mul1d LOCAL=1 K=20 $P -m systolic.evalgrid runs/mul1d_notype.pt 100 200 500 > logs/grid_mul1d_notype.log 2>&1
# moved from queue12: no-window ablations on the other four tasks (same budgets as their main runs)
#ASK=sortt LOCAL=0 TRAIN_MAX=16 BS=96 STEPS=6000 EVALS=16,24,32,48,64 $P -m systolic.train sort_loc0 > logs/sort_loc0.log 2>&1
#ASK=add LOCAL=0 TRAIN_MAX=10 BS=96 STEPS=8000 EVALS=10,20,30,50 $P -m systolic.train add_loc0 > logs/add_loc0.log 2>&1
#ASK=lcs LOCAL=0 TRAIN_MAX=16 BS=64 STEPS=12000 EVALS=16,20,30,50 $P -m systolic.train lcs_loc0 > logs/lcs_loc0.log 2>&1
#ASK=div LOCAL=0 TRAIN_MAX=16 BS=48 STEPS=12000 EVALS=16,24,32,48 $P -m systolic.train div_loc0 > logs/div_loc0.log 2>&1
