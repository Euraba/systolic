#!/bin/bash
# eval-only: plain-text sorting and LCS at 16x the training length
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
CKPT=runs/qtextsort.pt TASK=sortt MODE=sys EVALS=256 $P -m systolic.llm.qwen_text qtextsort_eval > logs/qtextsort_eval.log 2>&1
CKPT=runs/qtextlcs.pt TASK=lcs MODE=sys EVALS=256 $P -m systolic.llm.qwen_text qtextlcs_eval > logs/qtextlcs_eval.log 2>&1
