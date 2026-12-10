# Test plan (fixed for final runs)

All cases live in `tests/cases.json` (generated once by `tests/build_cases.py`; do not edit between final runs).
Synthetic data only: 5 customers, 9 appliances, 3 technicians, ~250 slots, 3 seeded visits (`data/seed_data.json`).
Session dates are fixed (mostly 2026-12-01, a Tuesday), so relative dates ("kal", "next Monday") have one right answer.

| Group | Count | Hinglish | What it covers | Pass criterion |
|---|---|---|---|---|
| N01-N12 pairs | 24 | 12 | the same 12 requests in English and Hinglish: simple, **missing details** (N02), **two asks** (N07, N08), **out of scope** (N06), memory save/recall/forget (N09-N11) | intent set, slot values, "what to ask next" vs gold |
| H01-H08 hard | 8 | 2 | two ACs (must ask which), visit id omitted, relative Hinglish date, two asks with missing details, unsupported appliance (laptop), greeting | as above |
| M01-M08 multi-step | 8 | 3 | find_slots -> book -> confirm; slot full -> alternatives -> customer picks (M02, M05, M07); reschedule; two writes in one request (M04); router + agent in one turn (M06); double "haan" must not duplicate (M08) | **expected end state of the DB** |
| R01-R08 rule refusals | 8 | 2 | same-day booking, other customer's visit, completed visit, same-day cancel, appliance already has an open visit, >30 days ahead, Sunday, open visit exists | DB unchanged + honest refusal |
| L01 returning customer | 3 sessions | 1 | 2026-12-01 / 12-07 / 12-14, each a fresh program start: consent before saving, preference **changes** (evening -> morning), "what do you remember", **forget**, memory used to pre-fill the time window, welcome-back from past event | 12 checks (facts, visits, replies, audit = 0 remaining) |
| STM01 long session | 12 turns | 0 | short-term memory and budget experiments; probes for facts from turns 1-3 | probe text present in context |

**Total: 51 test cases, 20 in Hinglish (39%)**, above the 30% required for V07. In addition the failure experiment (Task 3d) re-runs all 16 scenarios with 20% and 40% random tool failures, a 100% outage, a crash after ReAct step 1 followed by a restart, a replayed confirmation, ownership attacks and malformed tool arguments.

**Why this is good coverage.** Every required category has at least 3 cases, and every tool and every business rule in `rules.py` is hit by at least one case (book/cancel/reschedule/warranty/visits/policy; lead time, 30-day limit, Sunday, one open visit per appliance, same-day change, ownership). The 12 English/Hinglish pairs share the same gold labels, so any accuracy or token difference is due to the language alone. Multi-step cases are scored on the final database state rather than wording, so they test what actually happened.
