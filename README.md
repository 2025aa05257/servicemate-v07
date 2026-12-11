# ServiceMate V07: a tool-using conversational agent with memory

**AIMLCZG521 Conversational AI, Group Assignment 1. Group 114, variant V07**
Domain: **Appliance repair service**. Special challenge: **#2, mixed-language (Hinglish) customers**.

ServiceMate checks warranty and visit fees, books, reschedules and cancels technician visits through real tools on a SQLite database. It asks before any change, remembers customers across sessions (with consent, update and forget), and refuses out-of-scope requests. It never claims a success that did not happen.

![architecture](docs/architecture.png)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python -m servicemate.db --reset                        # synthetic data -> data/servicemate.db
SM_BACKEND=mock pytest -q tests/test_unit.py            # 9 unit tests, no GPU needed
```


On **BITS Prayogshala** (GPU), use the Hugging Face backend:
```bash
export SM_BACKEND=hf SM_MODEL=Qwen/Qwen2.5-7B-Instruct   # ~16 GB GPU in bf16; add SM_LOAD_4BIT=1 for <16 GB
python -m servicemate.app --customer C001 --date 2026-12-01 --session demo-1 --show-tokens
```
Other backends: `SM_BACKEND=ollama SM_MODEL=qwen2.5:7b`, or `SM_BACKEND=openai SM_API_BASE=http://host:8000` (vLLM / any OpenAI-compatible server). `SM_BACKEND=mock` is a rule-based stand-in that is **only** for offline tests. Never report its numbers as model results.

## Chat

```bash
python -m servicemate.app --customer C001 --date 2026-12-01 --session s1     # interactive
python -m servicemate.app --customer C001 --date 2026-12-07 --session s2     # later date = returning customer
python -m servicemate.app --customer C005 --date 2026-12-02 --session r1 --script tests/restart_part1.txt  # with SM_CRASH_AFTER_STEP=1
python -m servicemate.app --customer C005 --date 2026-12-02 --session r1 --script tests/restart_part2.txt  # same session = resume
```
The synthetic customers are C001 to C005 (see `data/seed_data.json`). Customers can write in English, Hinglish or Devanagari.

## Experiments (all numbers in the report come from the log)

```bash
bash experiments/run_all.sh            # full suite on GPU -> logs/final.jsonl -> results/tables.md
bash experiments/run_fast.sh           # deadline version (fewer repeats); 'A' / 'B' halves can run in parallel
python -m experiments.analyze --log logs/final.jsonl --lifecycle <session_id>   # rebuild tables + a lifecycle trace
```
| Task | Command (see `experiments/run.py`) | exp tag in log |
|---|---|---|
| 2a prompt v1 vs v2 | `run scenarios --prompts v1,v2 --exp prompt` | prompt |
| 2b/2c prompting methods, checks, recovery | `run nlu --methods zero_shot,few_shot,cot --exp nlu` | nlu |
| 2d generation settings | `run nlu --temps 0,0.4,0.8 --reps 3 --exp gen_settings` and `run scenarios --react-temps 0,0.7 --exp gen_settings_react` | gen_settings* |
| 3c ReAct vs baseline | `run scenarios --modes react,baseline --reps 2 --exp react_vs_baseline` | react_vs_baseline |
| 3d failures + restart | `run failures --reps 2` | failures |
| 4b short-term memory | `run stm` | stm |
| 4c/4d long-term memory, privacy | `run saga --ltm hybrid,recency` (each session = new process) | saga |
| 4e token budget | `run budget` | budget |
| 5a models | `run nlu --exp models` + `run scenarios --exp models` for each `SM_MODEL` | models |
| 5b/5c optimisation, cost | `run optimize`, then `analyze --conv-per-day N --price-in X --price-out Y` | optimize |
| 6 Hinglish + own improvement | `run nlu --hinglish 0,1 --exp hinglish`; `run nlu --grounding 0,1 --exp grounding` | hinglish, grounding |
| 7a reply quality | `run quality --sample 30 --source-exp react_vs_baseline` (+ human columns in `results/quality_sample.csv`) | quality |

To reproduce a run, record the following. `run_all.sh` saves `pip freeze` and `nvidia-smi` into `results/`.
- model id and quantisation (`SM_LOAD_4BIT`)
- generation settings (in `servicemate/config.py`, also logged with every `llm_call`)
- seed 42 for tool-failure injection
- batch size 1 (one request at a time)
- the fixed test set `tests/cases.json`
- token counts from the model's own tokenizer (logged as `tokenizer`)

## Repository map

| Path | What it is |
|---|---|
| `servicemate/agent.py` | conversation manager: lifecycle, routing (workflow / router / agent), confirmation, guard |
| `servicemate/nlu.py` | structured output (`TurnUnderstanding`), 3 prompting methods, checks + recovery ladder |
| `servicemate/tools.py`, `rules.py` | 8 tools with pydantic inputs, ownership checks, staging, idempotency, retries; business rules |
| `servicemate/react.py`, `baseline.py` | own ReAct loop with stopping rules / plan-then-execute baseline |
| `servicemate/state.py`, `stm.py`, `ltm.py`, `budget.py` | conversation state, short-term memory, long-term memory and privacy, token budget |
| `servicemate/lang.py`, `dates.py` | Hinglish challenge (detect, gloss, yes/no, reply language) / own improvement (date grounding) |
| `servicemate/llm.py`, `logger.py`, `tokens.py` | backends with exact token counts / PII-redacted JSONL log / tokenizer |
| `prompts/` | system prompt v1 and v2, NLU prompts, ReAct, summary, judge (kept separate from code) |
| `tests/` | `cases.json` (51 fixed cases), `test_plan.md` in docs, unit tests, restart scripts |
| `experiments/` | `run.py` (all experiments), `analyze.py` (tables from log), `run_all.sh` |
| `logs/final.jsonl` | **unedited** log of the final runs (commit it) |

## Privacy and safety
- Synthetic data only.
- Preferences are saved only after the customer agrees.
- "What do you remember about me?" is answered directly from the memory tables.
- Every query is filtered by the logged-in customer's ID, which never comes from the LLM.
- Names, phone numbers, emails, addresses and customer IDs are redacted (or hashed) before logging.

## AI assistance
This project was developed with help from an AI assistant (Claude), as disclosed in the report. Each team member reviewed, ran and is able to explain the parts they own.
