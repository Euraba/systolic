#!/bin/bash
# second training seed of the Qwen plain-text recipe (10k steps), same test instances
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
SEED=1 MODE=sys STEPS=10000 K=20 EVALS=10,20,50,100,200 $P -m systolic.llm.qwen_text qtextL_s1 > logs/qtextL_s1.log 2>&1
