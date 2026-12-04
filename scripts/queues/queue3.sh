#!/bin/bash
# fifth task: sorting digits (odd-even transposition), train lists <= 16
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
TASK=sortt LOCAL=1 TRAIN_MAX=16 BS=96 STEPS=6000 EVALS=16,24,32,48,64 $P -m systolic.train sort1 > logs/sort1.log 2>&1
TASK=sortt LOCAL=1 K=10 $P -m systolic.evalgrid runs/sort1.pt 128 256 512 > logs/grid_sort1.log 2>&1
