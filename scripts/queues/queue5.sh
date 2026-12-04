#!/bin/bash
# plain-text interface on the remaining row-major tasks (sorting, LCS), Qwen2.5-0.5B + LoRA
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
TASK=sortt TRAIN_MAX=16 MODE=sys STEPS=3000 EVALS=16,32,64,128 $P -m systolic.llm.qwen_text qtextsort > logs/qtextsort.log 2>&1
TASK=lcs TRAIN_MAX=16 MODE=sys STEPS=3000 EVALS=16,32,64,128 $P -m systolic.llm.qwen_text qtextlcs > logs/qtextlcs.log 2>&1
