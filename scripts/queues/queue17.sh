#!/bin/bash
# windows read off the data (stencil.py): 3x3 where the designed window has a spare column (multiplication, LCS, division)
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
# while kill -0 1730840 2>/dev/null; do sleep 60; done  # waited for the previous queue (PID on the original machine)
WIN=1,1 LOCAL=1 STEPS=4000 $P -m systolic.train loc1w11 > logs/loc1w11.log 2>&1
WIN=1,1 LOCAL=1 K=20 $P -m systolic.evalgrid runs/loc1w11.pt 100 200 500 > logs/grid_loc1w11.log 2>&1
TASK=lcs WIN=1,1 LOCAL=1 TRAIN_MAX=16 BS=64 STEPS=12000 $P -m systolic.train lcs2w11 > logs/lcs2w11.log 2>&1
TASK=lcs WIN=1,1 LOCAL=1 K=10 $P -m systolic.evalgrid runs/lcs2w11.pt 64 128 256 512 > logs/grid_lcs2w11.log 2>&1
TASK=div WIN=1,1 LOCAL=1 TRAIN_MAX=16 BS=48 STEPS=12000 $P -m systolic.train div1w11 > logs/div1w11.log 2>&1
TASK=div WIN=1,1 LOCAL=1 K=10 $P -m systolic.evalgrid runs/div1w11.pt 64 128 256 512 > logs/grid_div1w11.log 2>&1
