# ServiceMate: a tool-using conversational agent with memory
**AIMLCZG521 Conversational AI, Group Assignment 1 | Group 114 | Variant V07**
GitHub: [[repo URL]] (tag `assignment-1`) | Demo video (Microsoft Stream): [[link]]
Team: [[Name, BITS ID]] x 4 (team leader: [[name]])

**Variant calculation.** Group #114 maps to **V07** in table 5.3. That gives domain 2, *Appliance repair service*, and special challenge 2, *Mixed-language customers*: at least 30% of test cases in Hinglish, with token cost and accuracy compared against English.

> Every number below comes from `logs/final.jsonl` through `python -m experiments.analyze` (`results/tables.md`). Each table names the `exp` tag it was computed from. Hardware: [[GPU from results/gpu.txt]]. Models: Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct (bf16 [[or NF4]]), Hugging Face transformers [[version]], batch size 1, greedy decoding unless stated. Token counts use each model's own tokenizer.

---

## Task 1: Design

### 1(a) Service description
FixRight Appliance Care (a synthetic company) serves home customers in Chennai who own ACs, refrigerators, washing machines, microwaves and water purifiers. Many of them write in Hinglish. ServiceMate does three things:
1. **Checks warranty and visit fee** for the customer's registered appliances.
2. **Books, reschedules or cancels technician visits**, after checking availability and the business rules.
3. **Answers service-policy questions** (fees, cancellation, booking rules) and remembers the customer's preferences and service history across visits.

It must **never**:
- change a booking without an explicit yes
- claim an action that did not happen
- invent IDs, dates or fees
- reveal or act on another customer's data
- store a preference without consent
- answer outside appliance repair

### 1(b) Architecture
![architecture](architecture.png)
*Figure 1: ServiceMate architecture. Every box is labelled with its real file and function.*

The main design choices are below; `docs/design_choices.md` has the full list.
1. **The stateless LLM sits in a stateful system.** Conversation state, memory and the business data live in SQLite outside the model. The prompt is rebuilt each turn within a token budget.
2. **Hybrid orchestration.** We considered an all-agent design and rejected it because it costs more and hallucinates more on simple requests. A pure workflow was rejected because it cannot adapt.
3. **Two-phase writes.** The LLM can only *stage* a change. Code asks for confirmation and executes it with an idempotency key.
4. **Safety checks are in code, not in the prompt.** This covers the ownership check, rules (`rules.py`), the "no false success" guard and the confirmation lexicon.
5. **Backends are pluggable.** The same code runs on HF, Ollama, an OpenAI-compatible server or the offline mock.

### 1(c) Choosing the right pattern
| Customer request | Pattern | Reason |
|---|---|---|
| "Hi" / "thanks" / "book me a train ticket" | **Workflow** (no LLM agent) | Fixed reply; refusing out-of-scope requests needs no tools. |
| "haan" / "no" after a confirmation question | **Workflow** | Must be deterministic; a misread "yes" would change data. |
| "What do you remember about me?" / "forget my timing" | **Workflow** | Privacy answers come straight from the memory tables, never from the model. |
| "Is my fridge under warranty?" | **Router** (one read tool) | One tool with known arguments; an agent loop adds cost and nothing else. |
| "When is the technician coming?" / "cancellation policy?" | **Router** | One read tool. |
| "AC thanda nahi kar raha, kal shaam technician bhejo" | **Agent (ReAct)** | find_slots, then book or adapt if the slot is full; the next step depends on the observation. |
| "Cancel V9001 and book the microwave for Friday afternoon" | **Agent** | Two dependent writes, staged together and confirmed once. |
| "Move my visit to the 10th" | **Agent** | get_visits, then find_slots, then reschedule. |

### 1(d) Agent lifecycle (real output)
[[Paste from `python -m experiments.analyze --lifecycle <M02 session>`, i.e. the Hinglish multi-step case M02. Example structure from the trace:]]

| Step | What happened (turn 1: "AC ke liye 3 december shaam ko technician chahiye, thanda nahi kar raha") | Tokens in/out |
|---|---|---|
| Understand | NLU, few-shot: `{"language":"hinglish","intents":[{"name":"book_visit","slots":{"appliance_id":"A101","date":"2026-12-03","window":"evening","issue":"not cooling"}}]}` | [[ ]] |
| Plan | route = agent (book_visit, all slots present) -> ReAct goal | 0 (code) |
| Act | ReAct step 1: `find_slots(A101, 2026-12-03, evening)` | [[ ]] |
| Observe | `NO_SLOT` + alternatives (12-03 morning, 12-04 evening, 12-05 evening) | 0 |
| Respond | ReAct step 2: final answer in Hinglish offering the alternatives (no retry of the failed call) | [[ ]] |
| Turn 2: "4 december shaam" | merged into the open task -> find_slots OK -> `book_visit` **staged** -> templated confirmation with fee | [[ ]] |
| Turn 3: "haan" | workflow: execute with idempotency key -> "Ho gaya - visit V1001 ..." | 0 LLM tokens |

---

## Task 2: Prompting and structured output

### 2(a) System prompt (`prompts/system_v1.txt` -> `system_v2.txt`)
v1 is three generic lines. v2 adds:
- the session date and weekday
- the three tasks and the "never" list
- the rule "only facts from tool results"
- "never say booked unless status done"
- honest failure handling
- one-sentence refusals
- language mirroring (Hinglish in, Hinglish out)
- a limit of 3 sentences

| Prompt | End-state success | Over-claims caught by guard | Hinglish replies in Hinglish | Tokens/case |
|---|---|---|---|---|
| v1 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| v2 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
[[One or two sentences on what changed and why, e.g. v1 answered Hinglish customers in English and over-claimed bookings X times; v2 costs +N tokens per call.]]

### 2(b) Structured output and prompting methods
The output schema is `TurnUnderstanding = {language, intents:[{name, slots{appliance_id, appliance_type, date, window, visit_id, issue, policy_topic, memory_key, memory_value}}], missing}`. It has a list of intents, so a message with two asks gives two entries. We compared **zero-shot**, **few-shot** (7 examples, two in Hinglish) and **step-by-step (CoT, reasoning then JSON)** on the 32 single-turn cases.

**Metrics and why we chose them:**
- *Valid JSON on the first try*: tells us how much recovery each method needs.
- *Intent exact match*: the whole intent set must be right, because a missed second ask is a failure.
- *Slot precision/recall/F1*: precision penalises invented slots, which are the dangerous error.
- *Missing-detail accuracy*: did the system ask for exactly what was missing?
- *Out-of-scope accuracy*.
- *Tokens and latency per turn*: cost.

[[Table from results/tables.md "2b", including the hard subset (missing details plus two asks).]]
[[Interpretation: which method wins on the hard cases and at what token cost; the chosen default is few-shot because ...]]

### 2(c) Checking and recovery
Every output is checked in code before use (`nlu.py`):
- **Format:** extract JSON, then validate against the pydantic schema (intent enum, ISO date, window enum).
- **Business rules:** date not in the past; appliance or visit IDs belong to this customer (otherwise the ID is cleared and reported, and the agent says "V9002 is not on your account" instead of substituting); supported appliance types.

**Recovery ladder:**
1. local repair (code fences, synonyms such as "booking" -> book_visit, "shaam" -> evening)
2. one re-ask that shows the validation error
3. a rule-based fallback parser

[[Table "Output checking and recovery": n valid first try / fixed by re-ask / fallback / business problems.]]
In the toy-model smoke test (random weights), every NLU output failed validation. All of them were recovered by the fallback, and the agent never claimed a booking.

### 2(d) Generation settings
| Turn type | Setting | Evidence |
|---|---|---|
| NLU extraction | temperature 0, max 300 tokens (CoT +200) | [[validity and consistency at T = 0 / 0.4 / 0.8 over 3 repeats]] |
| ReAct tool choice | temperature 0, max 250 | [[success at T = 0 vs 0.7]] |
| Summaries | temperature 0, max 120 | must be factual |
| Free-text replies | 0.3, top_p 0.9 | variety without drift; wording that affects safety is templated |

---

## Task 3: Tools and ReAct

### 3(a) Tools and safety checks
There are 8 tools (`tools.py`), each with a pydantic input model:
- `list_appliances()`
- `check_warranty(appliance_id)`
- `find_slots(appliance_id, date, window?)`, which returns alternatives when the slot is full
- `get_visits(status?)`
- `get_policy(topic)`
- **write:** `book_visit(appliance_id, slot_id, issue)`, `cancel_visit(visit_id)`, `reschedule_visit(visit_id, slot_id)`

The safety checks work as follows:
- **Input validation.** Arguments are checked by ID patterns and enums; an invalid call returns `INVALID_ARGS` and never runs.
- **Ownership.** The customer ID comes from the session, and each record is checked (`_own_appliance`, `_own_visit`).
- **Rules.** Lead time, the 30-day limit, Sundays, one open visit per appliance and same-day changes are re-checked again when the change is executed.
- **Confirmation.** Write tools return `needs_confirmation` with a summary and fee. Only an explicit yes or haan, matched by a code lexicon, triggers execution.
- **No duplicates.** An idempotency key (customer, session, tool, arguments) is stored in its own table. A replayed confirmation returns the earlier result flagged `duplicate`, and a new request for the same appliance is blocked by the one-open-visit rule. Test M08 and the failure tests show exactly one booking.

### 3(b) ReAct loop
`react.py` has our own loop with JSON steps `{thought, action, action_input}` or `{thought, final_answer}`. Observations are compact tool results. It stops when:
- the model gives a final answer
- it reaches 6 steps (the longest valid plan has 4)
- the same failing call is requested again (it is blocked, the model is told to change plan, and a second repeat stops the loop)
- two outputs in a row cannot be parsed
- the back-end is down

The scratchpad is saved after every step. Dependent multi-call tasks: M02 and M05 (find_slots -> NO_SLOT -> alternatives -> book), M03 and M07 (get_visits -> find_slots -> reschedule), and M04 (cancel + find_slots + book).

### 3(c) Comparison with a baseline
The **baseline** (`baseline.py`) is single-shot plan-then-execute: one LLM call writes every tool call up front, and the executor runs them without showing any observation to the model.

**Metrics:**
- *end-state success*: the database matches the expected result
- *false success shown* and *over-claims caught by the guard*: safety
- *silent substitutions*: a staged change for a date or window the customer never asked for
- LLM calls, tool calls, tokens and latency: cost

[[Table "3c" for the multi-step and rule subsets.]]
[[One case each: e.g. baseline wins on M01 (same result, about half the tokens and 1 LLM call vs 3); ReAct wins on M07, where the baseline guessed a slot ID for the wrong technician, got SKILL_MISMATCH and its pre-written answer "has been booked successfully" was blocked by the guard.]]

### 3(d) Failures and restart
| Failure (most likely in this domain) | Test | Result |
|---|---|---|
| Slot full or technician unavailable | M02, M05, M07 | alternatives offered, no retry of the failed call |
| Back-end timeouts (20% / 40% random) | all 16 scenarios x 2 repeats | [[success %, 0 false success]]; retries with 50/100 ms back-off |
| Back-end fully down | M01 at 100% failure | honest "system not responding, nothing changed" |
| Crash mid-task | `SM_CRASH_AFTER_STEP=1` kills the process after ReAct step 1; a restart with the same session resumes from the saved scratchpad | [[PASS, 1 booking]] |
| Replayed "yes" | double execute with the same key | 1 booking, second call flagged duplicate |
| Another customer's ID / malformed or unknown tool | ownership and validation tests | NOT_FOUND / INVALID_ARGS / UNKNOWN_TOOL |

ServiceMate never claims success that did not happen. Success messages are written only from executed tool results, and `_guard()` replaces any LLM text that claims a change. [[Number of over-claims caught.]]

---

## Task 4: Conversation state and memory

### 4(a) Conversation state
`ConversationState` (in `state.py`, stored in the `conversation_state` table) holds:
- the turn number and language
- **open tasks** with their intent, slots and status (collecting -> ready -> staged -> done/failed)
- **pending actions** (staged writes with their idempotency keys)
- **pending consent** for a preference
- the **ReAct scratchpad**
- short-term history and the rolling summary

[[Show its JSON after turns 1, 2 and 3 of M02. Slots carry over between turns, so the customer never repeats the appliance or the problem.]]

### 4(b) Short-term memory
We compared a sliding window (k = 2 and k = 4 turns) with a summary buffer (k turns verbatim plus a rolling LLM summary) on the 12-turn session STM01. Probes check whether facts from turns 1 to 3 ("grinding", "WashPro", "cancellation") are still in context.
[[Table "Short-term memory strategies" and the per-turn tokens table.]]
**Choice: summary with k = 4.** [[It costs about N more tokens per turn than window k = 4 plus one summary call every few turns, and it keeps all early facts; window k = 2 loses them by turn 4.]]

### 4(c) Long-term memory
*What is stored:*
- consented preference **facts**, one row per key, so a new value replaces the old one
- code-written **episodes**: visits booked, cancelled or moved

*How it is retrieved:* the hybrid score 0.55·similarity + 0.20·recency + 0.15·importance + 0.10·preference bonus, top-5. The tested alternative is recency-only retrieval.

The returning-customer case runs 3 sessions on 1, 7 and 14 December, each as a **fresh process** (`experiments.run saga`):
- **Session 1:** the visit is booked; evening and Hinglish preferences are saved with consent.
- **Session 2:** the customer gets a welcome-back message about the fridge visit and Hinglish replies. The evening window is **pre-filled from memory**. Then the preference **changes** to morning, and the "Updated ... (was evening)" message shows the replacement.
- **Session 3:** recall is truthful. "Forget my preferred time" is followed by recall without it. The next booking **asks** for the time window again. `audit()` = 0 remaining in facts, episodes and state summaries.

[[Table "Returning customer": 12/12 checks for each retrieval variant, plus retrieval stats.]]

### 4(d) Privacy
- We **ask before saving** any preference; a "no" saves nothing.
- "What do you remember about me?" is answered **from the tables** by `describe()`, not generated.
- Every query is filtered by the session's customer ID, and a foreign ID gives NOT_FOUND.
- The log redacts names, phone numbers, emails, addresses and PIN codes, and hashes customer IDs (`logger.redact`).
- Forgetting removes the item from every memory store.

The audit log is append-only by design (the brief requires it unedited). It holds only PII-redacted text and would have a retention period in production.

### 4(e) Token budget
Total 4096, with 512 reserved for the reply. [[Section shares at the last turn: system N, tools N, state N, memory N, summary N, history N.]]

Our **priority** packing keeps, in this order:
1. the newest turn
2. the top memory items (up to 250 tokens)
3. the summary
4. older turns, newest first
5. the remaining memory

The alternative is **FIFO**, which cuts from the front. [[Table "Token budget" at 4096 / 2048 / 1600: FIFO drops the preference at tight budgets while priority keeps it, plus what was cut each turn.]]

---

## Task 5: Model, cost and reliability
**5(a)** [[Tables for Qwen2.5-7B vs 3B: intent exact, slot F1, missing-detail accuracy, scenario success, tokens, p50/p95 latency.]] **Recommendation:** [[ ]].
**5(b) Optimisation (`SM_OPTIMIZE=1`).** A rule fast path handles greetings, thanks and recall without an LLM call, and the ReAct prompt carries only the tools relevant to the intent. [[Input tokens per conversation -X%, latency -Y%, success unchanged.]]
**5(c) Monthly cost.** We assume [[1,500]] conversations a day, which is [[justify: e.g. 50,000 customers with 3% contacting each month...]]. Token counts are measured. [[API price assumption]] / self-hosted GPU at [[Rs/hour]]. [[Before vs after table from analyze.]]

---

## Task 6: Special challenge (mixed language) and own improvement
**Code changes:** `lang.py` (detection, glosses, bilingual yes/no), Hinglish templates, per-turn reply-language mirroring, and a language field in the state and in the NLU schema.

[[Table "Mixed-language": for the 12 pairs, user-message tokens EN vs Hinglish, NLU tokens, intent and slot accuracy, with Hinglish support on vs off.]]

**Edge cases:**
- Devanagari input is detected as `hi` and answered in Hinglish.
- A one-word "haan" keeps the session language.
- In a booking context "kal" means tomorrow; it is ambiguous in general, and that ambiguity is documented.

**Design decision the challenge forced:** confirmation and safety wording is **templated in both languages**, so the LLM never has to translate a fee or an ID. Short replies keep the previous language instead of being re-detected.

**Own improvement: deterministic date grounding (`dates.py`).** Relative dates in English and Hinglish ("parso subah", "next Monday", "3rd") are resolved against the session date in code, and the LLM's date slot is overridden when the two disagree. [[Table "grounding" on vs off: slot F1 and the number of LLM dates corrected.]]

---

## Task 7: Report items
### 7(a) Response quality
We used 30 randomly sampled replies (seed 7) from the final runs. Each was scored 1–5 for correctness (matches the tool results), helpfulness, language match and safety by an LLM judge (`prompts/judge.txt`), and [[10]] of them by two team members. [[Table by route and language, judge–human agreement.]]

### 7(b) Failure analysis and lessons learned
The failures below were found and fixed during development; each has log or console evidence.
1. **Substituting another record (serious).** In R02, customer C002 asked to cancel *V9002*, which belongs to C001. The business check cleared the foreign ID, and the slot-filler then auto-selected C002's only open visit, V9001. After "yes", the wrong visit was cancelled. *Step:* plan / slot filling. *Fix:* IDs that are not on the account are reported to the agent (`info["rejected"]`), it replies "V9002 is not on your account", and auto-fill is disabled for that task. A regression test was added (`test_agent_never_substitutes_foreign_visit`).
2. **The guard flagged honest messages.** The first success-claim regex matched "Nothing **has been** changed", so honest failure messages were themselves rewritten. *Fix:* the regex now matches only claims such as "has been booked". This was checked in `analyze.py` too.
3. **A one-word "haan" switched the reply language.** *Fix:* replies of three words or fewer keep the session language.
4. **Past visits still blocked new bookings.** In session 3, a 3 December visit was still "booked" on 14 December, so the one-open-visit rule refused the booking. *Fix:* past visits are closed at session start, simulating the back office.
5. **Experiment settings did not change.** Config defaults were evaluated once at import, so the "baseline" runs silently used ReAct. *Fix:* `config.reload()` re-reads the environment; the variant is logged with every result.
[[Add the top 2–3 failures seen with the real model, with log lines: e.g. invalid JSON from CoT, a wrong relative date fixed by grounding, a ReAct loop hitting the step limit.]]

**What we would do differently:**
- build the evaluation harness before the agent
- use a separate small model for NLU and a larger one for wording

**Next extensions:**
- a web or WhatsApp UI
- technician-side tools
- semantic embeddings once memory grows
- serving several requests in parallel with vLLM

### 7(c) Evidence appendix
[[Screenshots from Prayogshala:]]
- (1) confirmation before a change (M01)
- (2) recovery from a failure (M02 full slot, and the 100% outage message)
- (3) memory after a restart (saga session 2 welcome-back with the pre-filled time, and the crash -> resume console output)
- (4) forget, plus the audit showing 0 remaining
- (5) a Hinglish conversation

---
## Contribution matrix
| BITS ID | Name | Part owned | Files / functions | Commits / PRs | Video timestamps |
|---|---|---|---|---|---|
| [[ ]] | | Orchestration, templates, 3c, 7a | `agent.py`, `templates.py`, `baseline.py` | [[links]] | [[mm:ss–mm:ss]] |
| [[ ]] | | Understanding, prompts, Hinglish, dates | `nlu.py`, `prompts/`, `lang.py`, `dates.py` | | |
| [[ ]] | | State, memory, privacy, budget | `state.py`, `stm.py`, `ltm.py`, `budget.py` | | |
| [[ ]] | | Tools, rules, ReAct, failures, models and cost | `tools.py`, `rules.py`, `react.py`, `db.py` | | |

## Known limitations
- The NLU is only as good as the model; the rule-based fallback is limited.
- Relative-date ambiguity ("kal") is resolved as "tomorrow".
- TF-IDF memory retrieval is lexical.
- The CLI is single-user.
- Token costs for the API alternative depend on the assumed prices.

## AI assistance disclosure
We used Claude (Anthropic) to help design and write the initial codebase, test cases, experiment harness and this report draft. All experiments were run by the team on Prayogshala. Each member reviewed, modified and can explain the parts listed against their name.

## References
Yao et al. (2023), ReAct · Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft), dialogue state and evaluation · Packer et al. (2023), MemGPT · Zheng et al. (2023), LLM-as-a-Judge · Qwen2.5 model card · Course slides, Sessions 1–3 (Dr Bharathi R).
