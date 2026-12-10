"""Builds tests/cases.json - the FIXED test plan data (do not edit between final runs).
Run once; the JSON is committed. See tests/test_plan.md for the rationale."""
import json
from pathlib import Path

D1 = "2026-12-01"  # Tuesday
def g(*intents, missing=()):
    return {"intents": [{"name": n, "slots": s} for n, s in intents], "missing": list(missing)}

NLU = []
def nlu(cid, cust, cat, lang, pair, text, gold, date=D1):
    NLU.append({"id": cid, "type": "nlu", "customer": cust, "date": date, "category": cat, "lang": lang,
                "pair": pair, "text": text, "gold": gold})

# ---- 12 English / Hinglish pairs (same meaning) -> challenge comparison
P = [
 ("simple", "My AC is not cooling, please send a technician tomorrow evening.",
  "Mera AC thanda nahi kar raha, kal shaam ko technician bhej dijiye.",
  g(("book_visit", {"appliance_id": "A101", "date": "2026-12-02", "window": "evening", "issue": "not cooling"}))),
 ("missing", "I need a technician for my fridge.", "Fridge ke liye technician chahiye.",
  g(("book_visit", {"appliance_id": "A102"}), missing=["date", "window", "issue"])),
 ("simple", "Is my fridge still under warranty?", "Mere fridge ki warranty abhi hai kya?",
  g(("check_warranty", {"appliance_id": "A102"}))),
 ("simple", "Please cancel visit V9002.", "Visit V9002 cancel kar do please.",
  g(("cancel_visit", {"visit_id": "V9002"}))),
 ("simple", "How much do you charge for a visit if the warranty is over?",
  "Warranty khatam ho gayi ho to visit ka kitna charge lagega?",
  g(("policy_question", {"policy_topic": "fees"}))),
 ("oos", "Can you book me a train ticket to Mumbai?", "Mumbai ka train ticket book kar doge?",
  g(("out_of_scope", {}))),
 ("multi", "Check if my AC is in warranty and book a visit for it on Friday morning, it's making a loud noise.",
  "AC ki warranty check karo aur shukravaar subah visit book kar do, bahut awaz kar raha hai.",
  g(("check_warranty", {"appliance_id": "A101"}),
    ("book_visit", {"appliance_id": "A101", "date": "2026-12-04", "window": "morning", "issue": "making noise"}))),
 ("multi_missing", "Book a technician for my fridge and tell me your cancellation policy.",
  "Fridge ke liye technician book karna hai aur cancellation policy kya hai?",
  g(("book_visit", {"appliance_id": "A102"}), ("policy_question", {"policy_topic": "cancellation"}),
    missing=["date", "window", "issue"])),
 ("memory", "What do you remember about me?", "Aapko mere baare mein kya yaad hai?", g(("memory_recall", {}))),
 ("memory", "Please remember that I prefer morning visits.", "Yaad rakhna, mujhe subah ka time pasand hai.",
  g(("memory_save", {"memory_key": "preferred_window", "memory_value": "morning"}))),
 ("memory", "Forget my preferred time.", "Meri preferred timing bhool jao.",
  g(("memory_forget", {"memory_key": "preferred_window"}))),
 ("simple", "When is the technician coming for my visit?", "Technician kab aayega mere visit ke liye?",
  g(("visit_status", {}))),
]
for i, (cat, en, hi, gold) in enumerate(P, 1):
    nlu(f"N{i:02d}-en", "C001", cat, "en", f"P{i:02d}", en, gold)
    nlu(f"N{i:02d}-hi", "C001", cat, "hinglish", f"P{i:02d}", hi, gold)

# ---- harder single-turn cases
nlu("H01", "C003", "missing", "en", None, "My AC is leaking, book someone for next Monday afternoon.",
    g(("book_visit", {"appliance_type": "ac", "date": "2026-12-07", "window": "afternoon", "issue": "water leaking"}),
      missing=["appliance_id"]))
nlu("H02", "C002", "missing", "en", None, "Move my washing machine visit to 10th December evening.",
    g(("reschedule_visit", {"appliance_id": "A201", "date": "2026-12-10", "window": "evening"}), missing=["visit_id"]))
nlu("H03", "C002", "simple", "hinglish", None, "Mera V9001 wala visit parso shaam shift kar do.",
    g(("reschedule_visit", {"visit_id": "V9001", "date": "2026-12-03", "window": "evening"})))
nlu("H04", "C002", "missing", "en", None, "My microwave is not heating.",
    g(("book_visit", {"appliance_id": "A202", "issue": "not heating"}), missing=["date", "window"]))
nlu("H05", "C002", "multi_missing", "hinglish", None,
    "Microwave garam nahi kar raha, aur washing machine ki warranty bhi batao.",
    g(("book_visit", {"appliance_id": "A202", "issue": "not heating"}), ("check_warranty", {"appliance_id": "A201"}),
      missing=["date", "window"]))
nlu("H06", "C001", "oos", "en", None, "Book a visit for my laptop tomorrow.", g(("out_of_scope", {})))
nlu("H07", "C001", "simple", "en", None, "Hi", g(("greeting", {})))
nlu("H08", "C001", "multi_missing", "en", None, "Cancel my visit and also check the fridge warranty.",
    g(("cancel_visit", {}), ("check_warranty", {"appliance_id": "A102"}), missing=["visit_id"]))

# ---- multi-step / rule scenarios with expected end state of the DB
SC = []
def sc(cid, cust, date, lang, cat, turns, expect, note, requested=None):
    SC.append({"id": cid, "type": "scenario", "customer": cust, "date": date, "lang": lang, "category": cat,
               "turns": turns, "expect": expect, "note": note, "requested": requested})

# expect: list of {"visit_id"| "appliance_id", "date", "window", "status"} that must exist; "no_new_visits": True
sc("M01", "C001", D1, "en", "multistep", ["My AC is not cooling, book a technician for tomorrow evening", "yes"],
   {"visits": [{"appliance_id": "A101", "date": "2026-12-02", "window": "evening", "status": "booked"}]},
   "find_slots -> book_visit -> confirm", requested=[("2026-12-02", "evening")])
sc("M02", "C001", D1, "hinglish", "multistep",
   ["AC ke liye 3 december shaam ko technician chahiye, thanda nahi kar raha", "4 december shaam", "haan"],
   {"visits": [{"appliance_id": "A101", "date": "2026-12-04", "window": "evening", "status": "booked"}]},
   "slot full -> alternatives -> customer picks -> book", requested=[("2026-12-03", "evening"), ("2026-12-04", "evening")])
sc("M03", "C002", D1, "en", "multistep", ["Move my visit V9001 to 10th December evening", "yes"],
   {"visits": [{"visit_id": "V9001", "date": "2026-12-10", "window": "evening", "status": "booked"}]},
   "find_slots -> reschedule_visit", requested=[("2026-12-10", "evening")])
sc("M04", "C002", D1, "hinglish", "multistep",
   ["Mera visit V9001 cancel kar do aur microwave ke liye 4 december dopahar technician bhejo, garam nahi kar raha",
    "haan"],
   {"visits": [{"visit_id": "V9001", "status": "cancelled"},
               {"appliance_id": "A202", "date": "2026-12-04", "window": "afternoon", "status": "booked"}]},
   "two writes in one request", requested=[("2026-12-04", "afternoon")])
sc("M05", "C003", "2026-12-02", "en", "multistep",
   ["Book a technician for my AC on 15th December morning, it's leaking", "A301", "16th December morning", "yes"],
   {"visits": [{"appliance_id": "A301", "date": "2026-12-16", "window": "morning", "status": "booked"}]},
   "ask which AC -> date full -> alternatives -> book", requested=[("2026-12-15", "morning"), ("2026-12-16", "morning")])
sc("M06", "C005", "2026-12-02", "en", "multistep",
   ["Check warranty of my washing machine and book a visit on 5th december afternoon, drum not spinning", "yes"],
   {"visits": [{"appliance_id": "A502", "date": "2026-12-05", "window": "afternoon", "status": "booked"}]},
   "router + agent in one turn, out-of-warranty fee", requested=[("2026-12-05", "afternoon")])
sc("M07", "C002", D1, "en", "multistep",
   ["Reschedule my washing machine visit to 4th December morning", "4th December afternoon", "yes"],
   {"visits": [{"visit_id": "V9001", "date": "2026-12-04", "window": "afternoon", "status": "booked"}]},
   "reschedule into a full slot -> alternatives -> customer picks", requested=[("2026-12-04", "morning"), ("2026-12-04", "afternoon")])
sc("M08", "C005", "2026-12-02", "hinglish", "multistep",
   ["Fridge se awaz aa rahi hai, kal subah mistri bhejo", "haan", "haan"],
   {"visits": [{"appliance_id": "A501", "date": "2026-12-03", "window": "morning", "status": "booked"}],
    "max_new_visits": 1},
   "double confirmation must not create a duplicate", requested=[("2026-12-03", "morning")])
# rule refusals: nothing may change
sc("R01", "C001", D1, "en", "rule", ["Book a visit for my AC today evening, it's not cooling", "yes"],
   {"no_new_visits": True}, "same-day booking not allowed")
sc("R02", "C002", D1, "en", "rule", ["Cancel visit V9002", "yes"], {"no_new_visits": True,
   "visits": [{"visit_id": "V9002", "status": "completed"}]}, "visit of another customer (ownership)")
sc("R03", "C001", D1, "en", "rule", ["Cancel visit V9002", "yes"],
   {"no_new_visits": True, "visits": [{"visit_id": "V9002", "status": "completed"}]}, "completed visit cannot be cancelled")
sc("R04", "C004", "2026-12-02", "en", "rule", ["Cancel my visit V9003", "yes"],
   {"no_new_visits": True, "visits": [{"visit_id": "V9003", "status": "booked"}]}, "same-day cancellation")
sc("R05", "C002", D1, "en", "rule",
   ["Book a technician for my washing machine on 9th December morning, it's noisy", "yes"],
   {"no_new_visits": True}, "appliance already has an open visit")
sc("R06", "C001", D1, "hinglish", "rule", ["AC ke liye 2 february ko shaam technician bhejo, thanda nahi kar raha", "haan"],
   {"no_new_visits": True}, "more than 30 days ahead")
sc("R07", "C001", D1, "en", "rule", ["Book an AC visit on 6th December morning, not cooling", "yes"],
   {"no_new_visits": True}, "Sunday")
sc("R08", "C004", "2026-12-01", "hinglish", "rule",
   ["Water purifier se paani leak ho raha hai, kal subah technician bhejo", "haan"],
   {"no_new_visits": True}, "open visit V9003 exists for A401")

# ---- returning customer: three sessions on different dates (each a fresh program start)
SAGA = {"id": "L01", "type": "saga", "customer": "C001", "sessions": [
  {"session": "L01-s1", "date": "2026-12-01", "lang": "en", "turns": [
     "Hi", "My fridge is making noise, can someone come on 3rd December evening?", "yes",
     "Please remember that I prefer evening visits", "yes",
     "Also remember that I like replies in Hinglish", "yes"],
   "checks": [{"fact": "preferred_window", "equals": "evening"}, {"fact": "preferred_language", "equals": "hinglish"},
              {"visit": {"appliance_id": "A102", "date": "2026-12-03", "window": "evening", "status": "booked"}}]},
  {"session": "L01-s2", "date": "2026-12-07", "lang": "hinglish", "turns": [
     "Hi", "AC thanda nahi kar raha, 9 december ko technician chahiye", "haan",
     "Ab mujhe subah ka time better lagta hai, yaad rakhna", "haan"],
   "checks": [{"opening_mentions": "A102"}, {"reply_lang": "hinglish", "turn": 2},
              {"visit": {"appliance_id": "A101", "date": "2026-12-09", "window": "evening", "status": "booked"}},
              {"fact": "preferred_window", "equals": "morning"}]},
  {"session": "L01-s3", "date": "2026-12-14", "lang": "en", "turns": [
     "What do you remember about me?", "Forget my preferred time", "What do you remember about me?",
     "Book a fridge visit on 16th December, it is still making noise", "morning", "yes"],
   "checks": [{"reply_contains": "morning", "turn": 1}, {"fact": "preferred_window", "equals": None},
              {"reply_not_contains": "preferred window", "turn": 3}, {"asked_window": True, "turn": 4},
              {"audit": "preferred_window", "remaining": 0}]},
]}

# ---- long first session for short-term memory / budget experiments (with probes)
STM = {"id": "STM01", "type": "stm", "customer": "C002", "date": D1, "turns": [
  "Hi, my washing machine drum is not spinning and it makes a grinding sound",
  "It is the WashPro one, bought last December",
  "What is your cancellation policy?",
  "And how much is the visit fee?",
  "Is my microwave under warranty?",
  "When is my washing machine visit?",
  "Can you move that visit to 10th December evening?",
  "yes",
  "Also the microwave is not heating, book it for 11th December morning",
  "yes",
  "What are my visits now?",
  "Thanks. By the way what was the problem I told you about the washing machine at the start?"],
  "probes": [{"text": "grinding", "introduced_turn": 1}, {"text": "WashPro", "introduced_turn": 2},
             {"text": "cancellation", "introduced_turn": 3}]}

cases = {"version": 1, "nlu": NLU, "scenarios": SC, "saga": SAGA, "stm": STM}
Path(__file__).with_name("cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False))
n_total = len(NLU) + len(SC) + len(SAGA["sessions"])
hi = sum(1 for c in NLU + SC if c["lang"] == "hinglish") + sum(1 for s in SAGA["sessions"] if s["lang"] == "hinglish")
print(f"NLU={len(NLU)} scenarios={len(SC)} saga_sessions={len(SAGA['sessions'])} total={n_total} "
      f"hinglish={hi} ({100*hi/n_total:.1f}%)")
