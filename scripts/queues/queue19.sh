#!/bin/bash
# 2026-11-01: division with the 3x3 window that stencil.py reads off the data.
# Never trained before (queue18 was stopped at its start). The main division recipe is BS 48 x 12k steps (div1, 96 min
# on the 2060); this run keeps BS 48 and cuts the steps to fit one 45-min GPU slot (STEPS, default 4500 = 38% of the
# examples). Same evaluations as div1: dense 16-48, grid 64-512 (K=10), 512 x 32..384 (K=30).
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=${NAME:-div1w11b}
TASK=div WIN=1,1 LOCAL=1 TRAIN_MAX=16 BS=${BS:-48} STEPS=${STEPS:-4500} EVALS=16,24,32,48 $P -m systolic.train $N > logs/$N.log 2>&1
TASK=div WIN=1,1 LOCAL=1 K=10 $P -m systolic.evalgrid runs/$N.pt 64 128 256 512 > logs/grid_$N.log 2>&1
TASK=div WIN=1,1 LOCAL=1 K=30 $P -m systolic.evalgrid runs/$N.pt 512x32 512x128 512x256 512x384 > logs/grid_${N}_long.log 2>&1
