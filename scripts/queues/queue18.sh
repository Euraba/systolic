#!/bin/bash
# division with the 3x3 window read off the data (batch 48 runs out of memory: 24,000 x 24, the same examples)
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=div WIN=1,1 LOCAL=1 TRAIN_MAX=16 BS=24 STEPS=24000 $P -m systolic.train div1w11 > logs/div1w11.log 2>&1
TASK=div WIN=1,1 LOCAL=1 K=10 $P -m systolic.evalgrid runs/div1w11.pt 64 128 256 512 > logs/grid_div1w11.log 2>&1
TASK=div WIN=1,1 LOCAL=1 K=30 $P -m systolic.evalgrid runs/div1w11.pt 512x32 512x128 512x256 512x384 > logs/grid_div1w11_long.log 2>&1
