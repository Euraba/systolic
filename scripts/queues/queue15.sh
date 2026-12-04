#!/bin/bash
# Qwen 500/1000-digit evals with the streaming evaluator (re-run: self-check tolerance)
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
STREAM=1 CKPT=runs/qtextL.pt MODE=sys K=4 EVALS=500 $P -m systolic.llm.qwen_text qtextL_eval500 > logs/qtextL_eval500.log 2>&1
STREAM=1 CKPT=runs/qtextL.pt MODE=sys K=4 EVALS=1000 $P -m systolic.llm.qwen_text qtextL_eval1000 > logs/qtextL_eval1000.log 2>&1
