#!/usr/bin/env bash
# Deadline version of run_all.sh (~1,300 LLM calls instead of ~1,950). Same coverage of every task,
# fewer repeats. Usage:
#   bash experiments/run_fast.sh            # everything in one process
#   bash experiments/run_fast.sh A &  bash experiments/run_fast.sh B &   # two halves in parallel (GPU >= 40 GB, or 2 GPUs)
# Parallel halves use separate DB and log files; merge with:  cat logs/part_A.jsonl logs/part_B.jsonl > logs/final.jsonl
set -euo pipefail
PART=${1:-ALL}
export SM_BACKEND=${SM_BACKEND:-hf}
MAIN=${MAIN_MODEL:-Qwen/Qwen2.5-7B-Instruct}
ALT=${ALT_MODEL:-Qwen/Qwen2.5-3B-Instruct}
export SM_MODEL=$MAIN
if [ "$PART" = "ALL" ]; then export SM_LOG=${SM_LOG:-logs/final.jsonl}; else
  export SM_LOG=logs/part_$PART.jsonl SM_DB=data/servicemate_$PART.db; fi
mkdir -p results logs
pip freeze > results/pip_freeze.txt 2>/dev/null || true
nvidia-smi > results/gpu.txt 2>/dev/null || true
R="python -m experiments.run"
if [ "$PART" != "B" ]; then
  $R nlu --methods zero_shot,few_shot,cot --exp nlu                     # 2b/2c
  $R nlu --methods few_shot --temps 0,0.7 --reps 2 --exp gen_settings   # 2d
  $R scenarios --prompts v1,v2 --exp prompt                             # 2a
  $R scenarios --modes react,baseline --exp react_vs_baseline           # 3c
  $R failures --reps 1                                                  # 3d
  $R nlu --methods few_shot --hinglish 0,1 --exp hinglish               # 6
  $R nlu --methods few_shot --grounding 0,1 --exp grounding             # 6
fi
if [ "$PART" != "A" ]; then
  $R stm                                                                # 4b
  $R saga --ltm hybrid,recency                                          # 4c/4d
  $R budget --budgets 4096,1600                                         # 4e
  $R scenarios --react-temps 0.7 --exp gen_settings_react               # 2d (T=0 is in 'prompt' v2 rows)
  $R nlu --methods few_shot --exp models                                # 5a
  $R scenarios --exp models
  SM_MODEL=$ALT $R nlu --methods few_shot --exp models
  SM_MODEL=$ALT $R scenarios --exp models
  $R optimize                                                           # 5b/5c
fi
if [ "$PART" = "ALL" ]; then
  $R quality --sample 30 --source-exp react_vs_baseline                 # 7a
  python -m experiments.analyze --log "$SM_LOG"
fi
echo "Done part $PART"
