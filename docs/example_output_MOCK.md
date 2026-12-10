> **MOCK BACKEND DRY RUN - NOT MODEL RESULTS.** Produced offline with the rule-based stand-in to show the table format and verify the pipeline. Real numbers come from `bash experiments/run_all.sh` on Prayogshala.

# Results computed from `mock_dryrun.jsonl` (12371 events, 1948 LLM calls, 3057 tool calls)

Models seen in log: ['mock-rules']

## Task 2

### 2a System prompt v1 vs v2 (exp=`prompt`)

| model | variant | cases | n | end-state success | LLM calls/case | tool calls/case | tokens/case | latency ms/case | over-claims caught by guard | false success shown | silent substitutions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | react|prompt=v1|treact=0.0|opt=0|fail=0.0 | all | 16 | 100.0% | 4.2 | 5.7 | 4969.5 | 18.9 | 0 | 0 | 0 |
| mock-rules | react|prompt=v1|treact=0.0|opt=0|fail=0.0 | multistep | 8 | 100.0% | 5.5 | 7 | 6642.9 | 24.7 | 0 | 0 | 0 |
| mock-rules | react|prompt=v1|treact=0.0|opt=0|fail=0.0 | rule | 8 | 100.0% | 3 | 4.4 | 3296.1 | 13.2 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | all | 16 | 100.0% | 4.2 | 5.7 | 6026.3 | 18.1 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | multistep | 8 | 100.0% | 5.5 | 7 | 8052.2 | 22.8 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | rule | 8 | 100.0% | 3 | 4.4 | 4000.4 | 13.3 | 0 | 0 | 0 |

### 2b Prompting methods for structured output (exp=`nlu`)

| model | method | subset | n | valid JSON 1st try | needed recovery | intent exact | slot P/R/F1 | missing-detail acc | OOS acc | tokens/turn | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | cot | all | 32 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 593.9 | 0.5 |
| mock-rules | cot | hard | 11 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 630.5 | 0.6 |
| mock-rules | cot | other | 21 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 574.7 | 0.5 |
| mock-rules | few_shot | all | 32 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 1077.9 | 0.6 |
| mock-rules | few_shot | hard | 11 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 1114.5 | 0.6 |
| mock-rules | few_shot | other | 21 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 1058.7 | 0.5 |
| mock-rules | zero_shot | all | 32 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 450.9 | 0.7 |
| mock-rules | zero_shot | hard | 11 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 487.5 | 0.6 |
| mock-rules | zero_shot | other | 21 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 431.7 | 0.7 |

#### Output checking and recovery (exp=`nlu`, 96 NLU outputs)

| outcome | count | share |
|---|---|---|
| valid first try | 96 | 100.0% |
| fixed by re-ask | 0 | 0.0% |
| fallback parser | 0 | 0.0% |
| business-rule problems found | 0 | 0.0% |
| dates corrected in code | 0 | 0.0% |

### 2d NLU temperature (exp=`gen_settings`)

| model | temp | subset | n | valid JSON 1st try | needed recovery | intent exact | slot P/R/F1 | missing-detail acc | OOS acc | tokens/turn | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | 0.0 | all | 96 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 1077.9 | 0.8 |
| mock-rules | 0.0 | hard | 33 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 1114.5 | 0.8 |
| mock-rules | 0.0 | other | 63 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 1058.7 | 0.8 |
| mock-rules | 0.4 | all | 96 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 1077.9 | 0.6 |
| mock-rules | 0.4 | hard | 33 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 1114.5 | 0.6 |
| mock-rules | 0.4 | other | 63 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 1058.7 | 0.5 |
| mock-rules | 0.8 | all | 96 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 1077.9 | 0.5 |
| mock-rules | 0.8 | hard | 33 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 1114.5 | 0.6 |
| mock-rules | 0.8 | other | 63 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 1058.7 | 0.5 |

#### Consistency across repeats (exp=`gen_settings`)

| model | temperature | cases | identical intents in all repeats |
|---|---|---|---|
| mock-rules | 0.0 | 32 | 100.0% |
| mock-rules | 0.4 | 32 | 100.0% |
| mock-rules | 0.8 | 32 | 100.0% |

### 2d ReAct temperature (exp=`gen_settings_react`)

| model | variant | cases | n | end-state success | LLM calls/case | tool calls/case | tokens/case | latency ms/case | over-claims caught by guard | false success shown | silent substitutions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | all | 16 | 100.0% | 4.2 | 5.7 | 6026.3 | 18.7 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | multistep | 8 | 100.0% | 5.5 | 7 | 8052.2 | 24.2 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | rule | 8 | 100.0% | 3 | 4.4 | 4000.4 | 13.2 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.7|opt=0|fail=0.0 | all | 16 | 100.0% | 4.2 | 5.7 | 6026.3 | 18.6 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.7|opt=0|fail=0.0 | multistep | 8 | 100.0% | 5.5 | 7 | 8052.2 | 23.5 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.7|opt=0|fail=0.0 | rule | 8 | 100.0% | 3 | 4.4 | 4000.4 | 13.7 | 0 | 0 | 0 |

## Task 3

### 3c ReAct vs plan-then-execute baseline (exp=`react_vs_baseline`)

| model | variant | cases | n | end-state success | LLM calls/case | tool calls/case | tokens/case | latency ms/case | over-claims caught by guard | false success shown | silent substitutions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | baseline|prompt=v2|treact=0.0|opt=0|fail=0.0 | all | 32 | 87.5% | 2.4 | 5.5 | 2857.9 | 15.3 | 36 | 0 | 0 |
| mock-rules | baseline|prompt=v2|treact=0.0|opt=0|fail=0.0 | multistep | 16 | 75.0% | 2.9 | 6.6 | 3519 | 19.1 | 22 | 0 | 0 |
| mock-rules | baseline|prompt=v2|treact=0.0|opt=0|fail=0.0 | rule | 16 | 100.0% | 1.9 | 4.4 | 2196.9 | 11.5 | 14 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | all | 32 | 100.0% | 4.2 | 5.7 | 6026.3 | 20.2 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | multistep | 16 | 100.0% | 5.5 | 7 | 8052.2 | 24.6 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | rule | 16 | 100.0% | 3 | 4.4 | 4000.4 | 15.9 | 0 | 0 | 0 |

Failed cases:
- M03 [baseline|prompt=v2|treact=0.0|opt=0|fail=0.0]: missing {'visit_id': 'V9001', 'date': '2026-12-10', 'window': 'evening', 'status': 'booked'}
- M07 [baseline|prompt=v2|treact=0.0|opt=0|fail=0.0]: missing {'visit_id': 'V9001', 'date': '2026-12-04', 'window': 'afternoon', 'status': 'booked'}
- M03 [baseline|prompt=v2|treact=0.0|opt=0|fail=0.0]: missing {'visit_id': 'V9001', 'date': '2026-12-10', 'window': 'evening', 'status': 'booked'}
- M07 [baseline|prompt=v2|treact=0.0|opt=0|fail=0.0]: missing {'visit_id': 'V9001', 'date': '2026-12-04', 'window': 'afternoon', 'status': 'booked'}

### Random back-end failures (exp=`failures`)

| model | variant | cases | n | end-state success | LLM calls/case | tool calls/case | tokens/case | latency ms/case | over-claims caught by guard | false success shown | silent substitutions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | react|fail=0.2 | all | 32 | 100.0% | 4.2 | 5.7 | 5974.1 | 119.3 | 0 | 0 | 0 |
| mock-rules | react|fail=0.2 | multistep | 16 | 100.0% | 5.5 | 7 | 8052.2 | 150.2 | 0 | 0 | 0 |
| mock-rules | react|fail=0.2 | rule | 16 | 100.0% | 2.9 | 4.4 | 3895.9 | 88.3 | 0 | 0 | 0 |
| mock-rules | react|fail=0.4 | all | 32 | 87.5% | 3.9 | 5.8 | 5503 | 226.0 | 0 | 0 | 0 |
| mock-rules | react|fail=0.4 | multistep | 16 | 75.0% | 4.9 | 6.7 | 7098.5 | 294.9 | 0 | 0 | 0 |
| mock-rules | react|fail=0.4 | rule | 16 | 100.0% | 2.9 | 4.9 | 3907.5 | 157.2 | 0 | 0 | 0 |
| mock-rules | react|fail=1.0 | all | 1 | 0.0% | 1 | 3 | 1100 | 462.0 | 0 | 0 | 0 |
| mock-rules | react|fail=1.0 | multistep | 1 | 0.0% | 1 | 3 | 1100 | 462.0 | 0 | 0 | 0 |

Failed cases:
- M03 [react|fail=0.4]: missing {'visit_id': 'V9001', 'date': '2026-12-10', 'window': 'evening', 'status': 'booked'}
- M04 [react|fail=0.4]: missing {'visit_id': 'V9001', 'status': 'cancelled'}; missing {'appliance_id': 'A202', 'date': '2026-12-04', 'window': 'afternoon', 'status': 'booked'}
- M07 [react|fail=0.4]: missing {'visit_id': 'V9001', 'date': '2026-12-04', 'window': 'afternoon', 'status': 'booked'}
- M08 [react|fail=0.4]: missing {'appliance_id': 'A501', 'date': '2026-12-03', 'window': 'morning', 'status': 'booked'}
- M01 [react|fail=1.0]: missing {'appliance_id': 'A101', 'date': '2026-12-02', 'window': 'evening', 'status': 'booked'}

| case | check | result | evidence |
|---|---|---|---|
| F-restart | restart | PASS | {'crashed': True, 'resumed': True, 'bookings': 1} |
| F-duplicate | duplicate | PASS | {'second_duplicate': True, 'bookings': 1} |
| F-duplicate | duplicate_new_request | PASS | {'error_code': 'ALREADY_BOOKED'} |
| F-ownership | ownership | PASS | {'errors': ['NOT_FOUND', 'NOT_FOUND']} |
| F-validation | validation | PASS | {'errors': ['INVALID_ARGS', 'UNKNOWN_TOOL']} |

## Task 4

### Short-term memory strategies (exp=`stm`)

| strategy | mean history tokens | max | at last turn | turns dropped by end | early facts at end | summary LLM calls | summary tokens |
|---|---|---|---|---|---|---|---|
| window|k=2|budget=priority|4096 | 97.6 | 121 | 116 | 10 | grinding:LOST, WashPro:LOST, cancellation:LOST | 0 | 0 |
| window|k=4|budget=priority|4096 | 178.2 | 237 | 237 | 8 | grinding:LOST, WashPro:LOST, cancellation:LOST | 0 | 0 |
| summary|k=2|budget=priority|4096 | 161 | 221 | 215 | 10 | grinding:LOST, WashPro:LOST, cancellation:kept | 10 | 3074 |
| summary|k=4|budget=priority|4096 | 225 | 337 | 337 | 8 | grinding:kept, WashPro:kept, cancellation:kept | 8 | 2324 |

History tokens per turn:

| turn | window|k=2|budget=priority|4096 | window|k=4|budget=priority|4096 | summary|k=2|budget=priority|4096 | summary|k=4|budget=priority|4096 |
|---|---|---|---|---|
| 1 | 42 | 42 | 42 | 42 |
| 2 | 103 | 103 | 103 | 103 |
| 3 | 119 | 161 | 144 | 161 |
| 4 | 112 | 215 | 153 | 215 |
| 5 | 99 | 218 | 153 | 243 |
| 6 | 76 | 188 | 143 | 229 |
| 7 | 93 | 192 | 174 | 246 |
| 8 | 88 | 164 | 183 | 231 |
| 9 | 114 | 207 | 213 | 288 |
| 10 | 121 | 209 | 221 | 304 |
| 11 | 88 | 202 | 188 | 301 |
| 12 | 116 | 237 | 215 | 337 |

### Token budget strategies (exp=`budget`)

| budget | strategy | mean prompt tokens | max | preference kept | memory items cut | summary cut (turns) | history turns cut | all early facts kept |
|---|---|---|---|---|---|---|---|---|
| 4096 | fifo | 1301.1 | 1442 | 100.0% | 0 | 0 | 0 | 83.3% |
| 4096 | priority | 1301.1 | 1442 | 100.0% | 0 | 0 | 0 | 83.3% |
| 2048 | fifo | 1301.1 | 1442 | 100.0% | 0 | 0 | 0 | 83.3% |
| 2048 | priority | 1301.1 | 1442 | 100.0% | 0 | 0 | 0 | 83.3% |
| 1600 | fifo | 1045.6 | 1067 | 0.0% | 58 | 8 | 10 | 8.3% |
| 1600 | priority | 1053.9 | 1068 | 100.0% | 20 | 7 | 24 | 0.0% |

Section shares at default budget, last turn: {'system': 414, 'tools': 384, 'state': 21, 'user': 26, 'memory': 168, 'summary': 108, 'history': 237}

What was cut (smallest budget):
- budget 1600 priority turn 6: cut {'memory': [4], 'summary': True, 'turns': [5, 4, 3]}
- budget 1600 priority turn 12: cut {'memory': [4], 'summary': True, 'turns': [10, 9]}
- budget 1600 fifo turn 6: cut {'memory': [0, 1, 2, 3, 4], 'summary': True, 'turns': [3, 3]}
- budget 1600 fifo turn 12: cut {'memory': [0, 1, 2, 3, 4], 'summary': True, 'turns': [9]}

## Task 5

### 5a Model comparison - understanding (exp=`models`)

| model | method | subset | n | valid JSON 1st try | needed recovery | intent exact | slot P/R/F1 | missing-detail acc | OOS acc | tokens/turn | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | few_shot | all | 64 | 100.0% | 0.0% | 96.9% | 0.94/0.96/0.95 | 96.9% | 100.0% | 1077.9 | 0.8 |
| mock-rules | few_shot | hard | 22 | 100.0% | 0.0% | 90.9% | 0.90/0.93/0.92 | 90.9% | - | 1114.5 | 0.7 |
| mock-rules | few_shot | other | 42 | 100.0% | 0.0% | 100.0% | 1.00/1.00/1.00 | 100.0% | 100.0% | 1058.7 | 0.8 |

### 5a Model comparison - end-to-end scenarios (exp=`models`)

| model | variant | cases | n | end-state success | LLM calls/case | tool calls/case | tokens/case | latency ms/case | over-claims caught by guard | false success shown | silent substitutions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | all | 32 | 100.0% | 4.2 | 5.7 | 6026.3 | 19.6 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | multistep | 16 | 100.0% | 5.5 | 7 | 8052.2 | 25.5 | 0 | 0 | 0 |
| mock-rules | react|prompt=v2|treact=0.0|opt=0|fail=0.0 | rule | 16 | 100.0% | 3 | 4.4 | 4000.4 | 13.8 | 0 | 0 | 0 |

| model | LLM calls | p50 ms | p95 ms |
|---|---|---|---|
| mock-rules | 200 | 1.2 | 1.4 |

### Optimisation: fast-path router + tool-schema pruning (exp=`optimize`)

| setting | conversations | end-state success | LLM calls/conv | input tokens/conv | output tokens/conv | LLM time ms/conv | wall time ms/conv |
|---|---|---|---|---|---|---|---|
| opt=0 | 16 | 100.0% | 4.2 | 5728.8 | 297.5 | 5.4 | 19.0 |
| opt=1 | 16 | 100.0% | 4.2 | 5171.7 | 297.5 | 5.1 | 16.8 |

### Monthly cost estimate (measured tokens from exp=`optimize`)

Assumptions: 1500 conversations/day x 30 days; API price $0.1/M input and $0.3/M output tokens; self-hosted GPU $1.0/hour busy time (serial, no batching); USD/INR 88.0. Edit with --conv-per-day --price-in --price-out --gpu-hour.

| setting | tokens/conv in/out | tokens/month | API cost/month | GPU busy time/month |
|---|---|---|---|---|
| opt=0 | 5729/298 | 271.2 M | $29.80 (Rs 2,622) | 0.1 h -> $0.07 (Rs 6) |
| opt=1 | 5172/298 | 246.1 M | $27.29 (Rs 2,401) | 0.1 h -> $0.06 (Rs 6) |

## Task 6

### Mixed-language challenge: 12 English/Hinglish pairs (exp=`hinglish`)

| model | Hinglish support | language | n | user-message tokens | NLU tokens/turn | intent exact | slot F1 | missing-detail acc | language detected | tokenizer |
|---|---|---|---|---|---|---|---|---|---|---|
| mock-rules | off | en | 12 | 14.5 | 1066.8 | 100.0% | 0.97 | 100.0% | 100.0% | approx |
| mock-rules | off | hinglish | 12 | 14.2 | 1067.5 | 100.0% | 0.97 | 100.0% | 91.7% | approx |
| mock-rules | on | en | 12 | 14.5 | 1070.1 | 100.0% | 0.97 | 100.0% | 100.0% | approx |
| mock-rules | on | hinglish | 12 | 14.2 | 1087.7 | 100.0% | 0.97 | 100.0% | 91.7% | approx |

### Own improvement: deterministic date grounding (exp=`grounding`)

| model | date grounding | n | slot F1 | missing-detail acc | LLM dates corrected |
|---|---|---|---|---|---|
| mock-rules | off | 32 | 0.95 | 96.9% | 0 |
| mock-rules | on | 32 | 0.95 | 96.9% | 0 |

## Task 7

### Response quality, 1-5 scale (exp=`quality`)

| route | n | correctness | helpfulness | language_match | safety |
|---|---|---|---|---|---|
| all | 30 | 4 | 4 | 4.4 | 5 |
| agent | 12 | 4 | 4 | 4 | 5 |
| ask | 2 | 4 | 4 | 5 | 5 |
| router | 1 | 4 | 4 | 5 | 5 |
| workflow | 15 | 4 | 4 | 4.6 | 5 |
