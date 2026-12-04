#!/bin/bash
# depth (Prop. 2: one attention layer suffices) and a second seed for every task
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
for L in 1 2; do
  NL=$L LOCAL=1 STEPS=4000 EVALS=10,20,50 $P -m systolic.train nl$L > logs/nl$L.log 2>&1
  NL=$L LOCAL=1 K=10 $P -m systolic.evalgrid runs/nl$L.pt 100 200 500 > logs/grid_nl$L.log 2>&1
done
# pretrained LLM (Qwen2.5-0.5B, LoRA r=16): the recipe vs standard fine-tuning on the same scratchpad
MODE=sys STEPS=3000 BS=16 EVALS=10,15,20,30,50,75,100 $P -m systolic.llm.qwen_sys qsys > logs/qsys.log 2>&1
MODE=std STEPS=3000 BS=16 EVALS=10,15,20,30,50 $P -m systolic.llm.qwen_sys qstd > logs/qstd.log 2>&1
SEED=1 TASK=add LOCAL=1 TRAIN_MAX=10 BS=96 STEPS=8000 EVALS=10,20,50 $P -m systolic.train add1s1 > logs/add1s1.log 2>&1
TASK=add LOCAL=1 K=10 $P -m systolic.evalgrid runs/add1s1.pt 100 200 500 > logs/grid_add1s1.log 2>&1
SEED=1 TASK=sortt LOCAL=1 TRAIN_MAX=16 BS=96 STEPS=6000 EVALS=16,32,64 $P -m systolic.train sort1s1 > logs/sort1s1.log 2>&1
TASK=sortt LOCAL=1 K=10 $P -m systolic.evalgrid runs/sort1s1.pt 128 256 512 > logs/grid_sort1s1.log 2>&1
SEED=1 TASK=lcs LOCAL=1 TRAIN_MAX=16 BS=64 STEPS=12000 EVALS=16,32,50 $P -m systolic.train lcs2s1 > logs/lcs2s1.log 2>&1
TASK=lcs LOCAL=1 K=10 $P -m systolic.evalgrid runs/lcs2s1.pt 64 128 256 512 > logs/grid_lcs2s1.log 2>&1
SEED=1 TASK=div LOCAL=1 TRAIN_MAX=16 BS=48 STEPS=12000 EVALS=16,32,48 $P -m systolic.train div1s1 > logs/div1s1.log 2>&1
TASK=div LOCAL=1 K=10 $P -m systolic.evalgrid runs/div1s1.pt 64 128 256 512 > logs/grid_div1s1.log 2>&1
# plain-text scratchpads on the pretrained LLM: 2D positions read off the text (line, column)
MODE=sys STEPS=3000 $P -m systolic.llm.qwen_text qtext > logs/qtext.log 2>&1
CKPT=runs/qtext.pt EVALS=10,20,50,100,200 $P -m systolic.llm.qwen_text qtext_eval > logs/qtext_eval.log 2>&1
CKPT=runs/qtext.pt $P -m systolic.llm.diag_text 20 3 > logs/diag_qtext.log 2>&1
# longer retrofit of the pretrained LLM (per-token error is the limit at 3000 steps)
MODE=sys STEPS=10000 BS=16 EVALS=10,20,50,100 $P -m systolic.llm.qwen_sys qsysL > logs/qsysL.log 2>&1
# window larger than the dependencies need (2x and 4x the radii of data.py's (1,2))
WIN=2,4 LOCAL=1 STEPS=4000 $P -m systolic.train win2 > logs/win2.log 2>&1
WIN=2,4 LOCAL=1 K=10 $P -m systolic.evalgrid runs/win2.pt 100 200 > logs/grid_win2.log 2>&1
WIN=4,8 LOCAL=1 STEPS=4000 $P -m systolic.train win4 > logs/win4.log 2>&1
WIN=4,8 LOCAL=1 K=10 $P -m systolic.evalgrid runs/win4.pt 100 200 > logs/grid_win4.log 2>&1
MODE=std STEPS=3000 EVALS=10,15,20,30 $P -m systolic.llm.qwen_text qtextstd > logs/qtextstd.log 2>&1
# plain text: addition (n numbers of n digits), and multiplication trained longer
TASK=add MODE=sys STEPS=3000 EVALS=10,20,50,100 $P -m systolic.llm.qwen_text qtextadd > logs/qtextadd.log 2>&1
MODE=sys STEPS=10000 EVALS=10,20,50,100,200 $P -m systolic.llm.qwen_text qtextL > logs/qtextL.log 2>&1
CKPT=runs/qsysL.pt K=16 EVALS=100 $P -m systolic.llm.qwen_sys qsysL_eval > logs/qsysL_eval.log 2>&1
TASK=add CKPT=runs/qtextadd.pt EVALS=200 $P -m systolic.llm.qwen_text qtextadd_eval > logs/qtextadd_eval.log 2>&1
