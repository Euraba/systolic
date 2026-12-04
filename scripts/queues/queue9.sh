#!/bin/bash
# second seed of the headline 16k-step multiplication model (reviewer: one seed), same evaluation as loc1L
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
SEED=2 LOCAL=1 STEPS=16000 $P -m systolic.train loc1Ls2 > logs/loc1Ls2.log 2>&1
K=100 LOCAL=1 $P -m systolic.evalgrid runs/loc1Ls2.pt 20 50 100 500 > logs/big_loc1Ls2_a.log 2>&1
K=20 LOCAL=1 $P -m systolic.evalgrid runs/loc1Ls2.pt 200 1000 > logs/big_loc1Ls2_b.log 2>&1
