#!/bin/bash
# SmolLM2-360M plain text (down projection scaled by 1/64 for fp16), then single-ingredient ablations of the 3.2M model
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
S=$(ls -d ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-360M/snapshots/*)
CKPT=runs/qtext.pt MODE=sys EVALS=20,50 $P -m systolic.llm.qwen_text qtext_check2 > logs/qtext_check2.log 2>&1
QWEN=$S MODE=sys STEPS=10000 EVALS=10,15,20,30,50,100,200 $P -m systolic.llm.qwen_text stextL > logs/stextL.log 2>&1
LOCAL=1 ROPE=1d STEPS=4000 $P -m systolic.train win1d > logs/win1d.log 2>&1
LOCAL=1 ROPE=none STEPS=4000 $P -m systolic.train winnope > logs/winnope.log 2>&1
LOCAL=1 QOWN=1 STEPS=4000 $P -m systolic.train winqown > logs/winqown.log 2>&1
QWEN=$S MODE=std STEPS=3000 EVALS=10,15,20,30 $P -m systolic.llm.qwen_text stextstd > logs/stextstd.log 2>&1
# local non-attention baseline (reviewer): an MLP on exactly the window's tokens, same scratchpad, data and steps
ARCH=mlp STEPS=4000 EVALS=10,15,20,30,50,75,100,200 $P -m systolic.train mlpwin > logs/mlpwin.log 2>&1
# larger test sets at the longest lengths (reviewer): supersets of the earlier instances (same seeds)
K=100 LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 500 > logs/big_loc1L_d.log 2>&1
K=20 LOCAL=1 $P -m systolic.evalgrid runs/loc1L.pt 1000 > logs/big_loc1L_e.log 2>&1
TASK=div LOCAL=1 K=30 $P -m systolic.evalgrid runs/div1.pt 512 > logs/big_div1.log 2>&1
TASK=lcs LOCAL=1 K=30 $P -m systolic.evalgrid runs/lcs2.pt 512 > logs/big_lcs2.log 2>&1
TASK=sortt LOCAL=1 K=30 $P -m systolic.evalgrid runs/sort1.pt 512 > logs/big_sort1.log 2>&1
TASK=add LOCAL=1 K=30 $P -m systolic.evalgrid runs/add1.pt 500 > logs/big_add1.log 2>&1
# SmolLM2: window evaluator vs dense forward on the trained model (startup diff was 0.38 at init vs Qwen's 0.08)
QWEN=$(ls -d ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-360M/snapshots/*) CKPT=runs/stextL.pt $P -m systolic.llm.diag_text 20 3 > logs/diag_stextL.log 2>&1
