# Running on BITS Prayogshala + team split

## 1. One-time setup (any member)
```bash
git clone <your-repo> servicemate-v07 && cd servicemate-v07
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # add bitsandbytes if the GPU has < 16 GB
python -m servicemate.db --reset
SM_BACKEND=mock pytest -q tests/test_unit.py
export SM_BACKEND=hf SM_MODEL=Qwen/Qwen2.5-7B-Instruct
python -m servicemate.app --customer C001 --date 2026-12-01 --session smoke --show-tokens   # first run downloads ~15 GB
```
If Prayogshala gives you a Jupyter notebook, run the same commands with `!` in a cell. Keep the `nohup bash experiments/run_all.sh > run.out &` job running. The full suite is about 1,500 to 2,500 LLM calls, which takes roughly 1.5 to 3 hours on a single A100 or L4 for the 7B model.

**Quick sanity check first.** Run `python -m experiments.run nlu --methods few_shot --only N0` and look at the output. If JSON validity is poor, read `logs/*.jsonl` before starting the full suite.

## 2. Suggested ownership (each member: one code part, one test/evaluation activity, one review)

| Member | Owns (code) | Runs / evaluates | Reviews |
|---|---|---|---|
| M1 (team lead) | `agent.py` orchestration + `templates.py`; Task 1 diagram and pattern table | 3c ReAct vs baseline, 7a quality (human ratings), video assembly | M3's memory code |
| M2 | `nlu.py`, prompts (`prompts/`), `lang.py`, `dates.py` | 2a prompt v1/v2, 2b methods, 2d settings, Task 6 Hinglish + grounding | M1's agent |
| M3 | `state.py`, `stm.py`, `ltm.py`, `budget.py` | 4b STM, 4c saga, 4d privacy demo, 4e budget | M4's tools |
| M4 | `tools.py`, `rules.py`, `react.py`, `baseline.py`, `db.py` | 3d failures + restart, 5a models, 5b/5c cost | M2's NLU |

Each member should make **their own real commits**:
- improvements or tuning to their part (e.g. a prompt revision based on their 2a results; a different window size)
- experiment runs and results
- their report section and their review comments (as a PR comment or a `docs/reviews/*.md` file)

The contribution matrix links to those commits.

## 3. Things you must do yourselves
1. Run `experiments/run_all.sh` on Prayogshala and commit `logs/final.jsonl` **unedited**, plus `results/`.
2. Take screenshots of the Prayogshala console for the evidence appendix. You need at least three:
   - confirmation before a change (M01)
   - recovery from a failure (M02 full slot, or `failures` with an outage)
   - memory after a restart (saga session 2, plus the crash/restart test)
3. Fill in the human-rating columns in `results/quality_sample.csv` (at least 10 rows; two raters if possible).
4. Replace every `[[...]]` placeholder in the report with numbers from `results/tables.md`.
5. Record the 12–20 minute video on Microsoft Stream and give faculty access. Each member shows their commits, explains one design decision, runs a test, and describes a problem they solved.
6. Tag the final version `assignment-1`, give faculty access to the repo, and name the ZIP `<BITS_ID>_V07_MP1.zip`.
