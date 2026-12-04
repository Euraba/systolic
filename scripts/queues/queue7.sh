#!/bin/bash
# second model family: SmolLM2-360M (Llama architecture) on plain-text multiplication, after queue6
cd "$(dirname "$0")/../.."
# while kill -0 606632 2>/dev/null; do sleep 60; done  # waited for the previous queue (PID on the original machine)
P=${PYTHON:-python}
S=$(ls -d ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-360M/snapshots/*)
QWEN=$S MODE=sys STEPS=10000 EVALS=10,15,20,30,50,100,200 $P -m systolic.llm.qwen_text stextL > logs/stextL.log 2>&1
QWEN=$S MODE=std STEPS=3000 EVALS=10,15,20,30 $P -m systolic.llm.qwen_text stextstd > logs/stextstd.log 2>&1
# single-ingredient ablations of the 3.2M model (reviewer): exact window kept, one other piece removed
LOCAL=1 ROPE=1d STEPS=4000 $P -m systolic.train win1d > logs/win1d.log 2>&1
LOCAL=1 ROPE=none STEPS=4000 $P -m systolic.train winnope > logs/winnope.log 2>&1
LOCAL=1 QOWN=1 STEPS=4000 $P -m systolic.train winqown > logs/winqown.log 2>&1
