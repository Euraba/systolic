#!/bin/bash
# after loc0: longer LOCAL=1 training (per-token error is the only failure mode at 500 digits), then long evals
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
# while kill -0 66838 2> /dev/null; do sleep 15; done  # waited for the previous queue (PID on the original machine)
LOCAL=1 STEPS=16000 $P -m systolic.train loc1L > logs/loc1L.log 2>&1
LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 100 200 500 1000 > logs/grid_loc1L.log 2>&1
# ablations (4000 steps each, plain causal attention since the local mask is defined on (row, col))
POS1D=1 LOCAL=0 STEPS=4000 $P -m systolic.train pos1d > logs/pos1d.log 2>&1
LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 1000 > logs/grid_loc1L_1000.log 2>&1  # lean evaluator: ~1M-token scratchpads
QOWN=1 LOCAL=0 STEPS=4000 $P -m systolic.train qown > logs/qown.log 2>&1
# ablations with a row band (|drow|<=1, any column): target vs own-position queries; column locality vs dilution
LOCAL=2 STEPS=4000 $P -m systolic.train band > logs/band.log 2>&1
QOWN=1 LOCAL=2 STEPS=4000 $P -m systolic.train bandown > logs/bandown.log 2>&1
# second task: binary long division, both operands long (train <= 16 bits)
TASK=div LOCAL=1 TRAIN_MAX=16 STEPS=8000 $P -m systolic.train div1 > logs/div1.log 2>&1
TASK=div LOCAL=1 $P -m systolic.evalgrid runs/div1.pt 64 128 256 512 > logs/grid_div1.log 2>&1
# third task: LCS length of two binary strings (difference-DP + decimal counter), train <= 16
TASK=lcs LOCAL=1 TRAIN_MAX=16 STEPS=8000 $P -m systolic.train lcs1 > logs/lcs1.log 2>&1
TASK=lcs LOCAL=1 $P -m systolic.evalgrid runs/lcs1.pt 64 128 256 512 > logs/grid_lcs1.log 2>&1
# larger evaluation of the main multiplication model (new seeds), and asymmetric shapes
K=100 LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 20 50 100 > logs/big_loc1L_a.log 2>&1
K=20 LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 200 500 1000x10 10x1000 300x50 50x300 > logs/big_loc1L_b.log 2>&1
K=5 LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 1000 > logs/big_loc1L_c.log 2>&1
# division again: batch 48 (scratchpads up to 577 tokens; batch 128 ran out of memory), dense evals only up to 48 bits
TASK=div LOCAL=1 TRAIN_MAX=16 BS=48 STEPS=12000 EVALS=16,24,32,48 $P -m systolic.train div1 > logs/div1.log 2>&1
TASK=div LOCAL=1 $P -m systolic.evalgrid runs/div1.pt 64 128 256 512 > logs/grid_div1.log 2>&1
# LCS with a binary counter (the decimal counter of lcs1 never saw a tens digit > 1 in training)
TASK=lcs LOCAL=1 TRAIN_MAX=16 STEPS=8000 EVALS=16,20,30,50,75,100 $P -m systolic.train lcs2 > logs/lcs2.log 2>&1
TASK=lcs LOCAL=1 $P -m systolic.evalgrid runs/lcs2.pt 64 128 256 512 > logs/grid_lcs2.log 2>&1
# robustness: a second seed; and a smaller training range (1-5 digits)
SEED=1 LOCAL=1 STEPS=8000 $P -m systolic.train loc1s1 > logs/loc1s1.log 2>&1
K=20 LOCAL=1 $P -m systolic.evalgrid runs/loc1s1.pt 100 200 500 > logs/grid_loc1s1.log 2>&1
LOCAL=1 TRAIN_MAX=5 STEPS=8000 EVALS=5,10,20,50,100 $P -m systolic.train loc1t5 > logs/loc1t5.log 2>&1
K=20 LOCAL=1 $P -m systolic.evalgrid runs/loc1t5.pt 100 200 500 > logs/grid_loc1t5.log 2>&1
TASK=div LOCAL=1 K=5 $P -m systolic.evalgrid runs/div1.pt 512 > logs/grid_div1_512.log 2>&1
# LCS binary counter again (the first attempt ran out of memory next to an evaluation I ran by hand): batch 64
TASK=lcs LOCAL=1 TRAIN_MAX=16 BS=64 STEPS=12000 EVALS=16,20,30,50 $P -m systolic.train lcs2 > logs/lcs2.log 2>&1
TASK=lcs LOCAL=1 $P -m systolic.evalgrid runs/lcs2.pt 64 128 256 512 > logs/grid_lcs2.log 2>&1
