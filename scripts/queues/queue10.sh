#!/bin/bash
# one model, one generic window (|dr|<=2, |dc|<=2), all five tasks (reviewer: windows/formats tuned per task?)
cd "$(dirname "$0")/../.."
# while kill -0 708484 2>/dev/null; do sleep 60; done  # waited for the previous queue (PID on the original machine)
P=${PYTHON:-python}
TASK=multi BS=48 STEPS=30000 EVALS=10,20,50 $P -m systolic.train joint > logs/joint.log 2>&1
TASK=multi EVAL_TASK=mul LOCAL=1 K=20 $P -m systolic.evalgrid runs/joint.pt 20 50 100 200 500 > logs/grid_joint_mul.log 2>&1
TASK=multi EVAL_TASK=mul LOCAL=1 K=5 $P -m systolic.evalgrid runs/joint.pt 1000 >> logs/grid_joint_mul.log 2>&1
TASK=multi EVAL_TASK=add LOCAL=1 K=10 $P -m systolic.evalgrid runs/joint.pt 20 50 100 200 500 > logs/grid_joint_add.log 2>&1
for t in sort lcs div; do
  TASK=multi EVAL_TASK=$t LOCAL=1 K=10 $P -m systolic.evalgrid runs/joint.pt 32 64 128 256 512 > logs/grid_joint_$t.log 2>&1
done
# fixed distance penalty sweep (reviewer: is a hard window needed, or a steep enough penalty?)
for s in 6 10; do LOCAL=4 SLOPE=$s STEPS=4000 EVALS=10,15,20,30,50,75 $P -m systolic.train steep$s > logs/steep$s.log 2>&1; done
# joint at BS=48 OOMed in backward at step 0 (5x5 window: more keys per query than div1's own); retry at BS=32
TASK=multi BS=32 STEPS=30000 EVALS=10,20,50 $P -m systolic.train joint > logs/joint.log 2>&1
TASK=multi EVAL_TASK=mul LOCAL=1 K=20 $P -m systolic.evalgrid runs/joint.pt 20 50 100 200 500 > logs/grid_joint_mul.log 2>&1
TASK=multi EVAL_TASK=mul LOCAL=1 K=5 $P -m systolic.evalgrid runs/joint.pt 1000 >> logs/grid_joint_mul.log 2>&1
TASK=multi EVAL_TASK=add LOCAL=1 K=10 $P -m systolic.evalgrid runs/joint.pt 20 50 100 200 500 > logs/grid_joint_add.log 2>&1
for t in sort lcs div; do
  TASK=multi EVAL_TASK=$t LOCAL=1 K=10 $P -m systolic.evalgrid runs/joint.pt 32 64 128 256 512 > logs/grid_joint_$t.log 2>&1
done
# reviewer: 3 seeds for the key ablation configs (seed 0 = existing loc1, loc0, win1d, band)
for s in 1 2; do
  SEED=$s LOCAL=1 STEPS=4000 $P -m systolic.train abl_full_s$s > logs/abl_full_s$s.log 2>&1
  SEED=$s LOCAL=0 STEPS=4000 $P -m systolic.train abl_loc0_s$s > logs/abl_loc0_s$s.log 2>&1
  SEED=$s LOCAL=1 ROPE=1d STEPS=4000 $P -m systolic.train abl_win1d_s$s > logs/abl_win1d_s$s.log 2>&1
  SEED=$s LOCAL=2 STEPS=4000 $P -m systolic.train abl_band_s$s > logs/abl_band_s$s.log 2>&1
done
