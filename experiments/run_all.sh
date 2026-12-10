#!/usr/bin/env bash
# Full experiment suite for the report. Run from the repo root on Prayogshala (GPU).
# Every run appends to logs/final.jsonl; tables are rebuilt from it at the end.
set -euo pipefail
export SM_BACKEND=${SM_BACKEND:-hf}
export SM_LOG=${SM_LOG:-logs/final.jsonl}
MAIN=${MAIN_MODEL:-Qwen/Qwen2.5-7B-Instruct}
ALT=${ALT_MODEL:-Qwen/Qwen2.5-3B-Instruct}
export SM_MODEL=$MAIN
pip freeze > results/pip_freeze.txt
nvidia-smi > results/gpu.txt 2>/dev/null || true
python -m servicemate.db --reset
R="python -m experiments.run"
$R nlu --methods zero_shot,few_shot,cot --exp nlu                 # 2b + 2c
$R nlu --methods few_shot --temps 0,0.4,0.8 --reps 3 --exp gen_settings   # 2d
$R scenarios --react-temps 0,0.7 --exp gen_settings_react         # 2d
$R scenarios --prompts v1,v2 --exp prompt                         # 2a
$R scenarios --modes react,baseline --reps 2 --exp react_vs_baseline   # 3c
$R failures --reps 2                                              # 3d
$R stm                                                            # 4b
$R saga --ltm hybrid,recency                                      # 4c / 4d
$R budget                                                         # 4e
$R nlu --methods few_shot --exp models                            # 5a (main model)
$R scenarios --exp models
SM_MODEL=$ALT $R nlu --methods few_shot --exp models              # 5a (second model)
SM_MODEL=$ALT $R scenarios --exp models
$R optimize                                                       # 5b / 5c
$R nlu --methods few_shot --hinglish 0,1 --exp hinglish           # 6 challenge
$R nlu --methods few_shot --grounding 0,1 --exp grounding         # 6 own improvement
$R quality --sample 30 --source-exp react_vs_baseline             # 7a (judge = main model)
python -m experiments.analyze --log "$SM_LOG"
echo "Done: see results/tables.md"
