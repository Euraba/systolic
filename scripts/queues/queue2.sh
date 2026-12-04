#!/bin/bash
# reviewer-facing additions: soft window (learned 2D distance penalty, no mask)
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
LOCAL=3 STEPS=4000 EVALS=10,15,20,30,50,75 $P -m systolic.train soft > logs/soft.log 2>&1
# multi-operand addition (length AND count generalization; prior best ~2-3x, Cho et al. ICLR'25): train <= 10 x <= 10
TASK=add LOCAL=1 TRAIN_MAX=10 BS=96 STEPS=8000 EVALS=10,20,30,50 $P -m systolic.train add1 > logs/add1.log 2>&1
TASK=add LOCAL=1 K=10 $P -m systolic.evalgrid runs/add1.pt 100 200 500 1000x2 10x1000 100x10 10x100 > logs/grid_add1.log 2>&1
# fixed steep distance penalty (slope 3 per row/column on every head), no mask: is a bounded effective scope enough?
LOCAL=4 SLOPE=3 STEPS=4000 EVALS=10,15,20,30,50,75 $P -m systolic.train steep3 > logs/steep3.log 2>&1
