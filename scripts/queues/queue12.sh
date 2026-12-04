#!/bin/bash
# review 5: remove the next-type oracle; no-window ablations on the other four tasks (same budgets as their main runs)
cd "$(dirname "$0")/../.."
# while kill -0 803782 2>/dev/null; do sleep 30; done  # waited for the previous queue (PID on the original machine)
P=${PYTHON:-python}
NOTYPE=1 LOCAL=1 STEPS=4000 $P -m systolic.train notype > logs/notype.log 2>&1
NOTYPE=1 LOCAL=1 K=20 $P -m systolic.evalgrid runs/notype.pt 100 200 > logs/grid_notype.log 2>&1
# review 5: operands from a one-line prompt (b given once in row 0; the model copies its digits down a shrinking triangle)
TASK=mul1d LOCAL=1 STEPS=8000 $P -m systolic.train mul1d > logs/mul1d.log 2>&1
TASK=mul1d LOCAL=1 K=20 $P -m systolic.evalgrid runs/mul1d.pt 100 200 500 > logs/grid_mul1d.log 2>&1
# review 5: Qwen with 2D positions and target-positioned queries but no window (causal), the no-window ablation for the LLM
MODE=sys NOWIN=1 STEPS=3000 EVALS=10,15,20,30 $P -m systolic.llm.qwen_text qtextnowin > logs/qtextnowin.log 2>&1
#ASK=sortt LOCAL=0 TRAIN_MAX=16 BS=96 STEPS=6000 EVALS=16,24,32,48,64 $P -m systolic.train sort_loc0 > logs/sort_loc0.log 2>&1
#ASK=add LOCAL=0 TRAIN_MAX=10 BS=96 STEPS=8000 EVALS=10,20,30,50 $P -m systolic.train add_loc0 > logs/add_loc0.log 2>&1
#ASK=lcs LOCAL=0 TRAIN_MAX=16 BS=64 STEPS=12000 EVALS=16,20,30,50 $P -m systolic.train lcs_loc0 > logs/lcs_loc0.log 2>&1
#ASK=div LOCAL=0 TRAIN_MAX=16 BS=48 STEPS=12000 EVALS=16,24,32,48 $P -m systolic.train div_loc0 > logs/div_loc0.log 2>&1
