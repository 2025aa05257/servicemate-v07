"""Deterministic rule-based stand-in for an LLM.

Two uses:
  1. rule_nlu() is the LAST step of the NLU recovery ladder (nlu.py) when the
     real model's output cannot be repaired.
  2. SM_BACKEND=mock runs the whole pipeline offline (CI / unit tests / quick
     demo without a GPU). Its numbers are NOT model results - never report them
     as such. The real experiments use SM_BACKEND=hf on Prayogshala.
"""
from __future__ import annotations

import json
import re
from datetime import date

from . import dates, lang, rules

OOS = re.compile(r"\b(flight|train|ticket|loan|emi|stock|share price|pizza|food|movie|doctor|medicine|recipe|"
                 r"cricket|hotel|taxi|cab|joke|politic|election|weather|laptop|mobile phone|iphone|car |bike|"
                 r"tv repair|television|password|bank account|homework|poem)\b", re.I)
ISSUES = [
    (r"thanda nahi|not cooling|no cooling|cooling (nahi|not)|warm air", "not cooling"),
    (r"leak|tapak|paani aa|water (coming|dripping)", "water leaking"),
    (r"nois|awaz|awaaz|sound|grinding", "making noise"),
    (r"not spinning|spin nahi|ghoom nahi|drum", "drum not spinning"),
    (r"not heating|garam nahi|heat nahi", "not heating"),
    (r"(nahi|nhi) chal (raha|rahi)|not working|band (ho|pada)|dead|kharab|not turning on|start nahi", "not working"),
    (r"smell|badboo|smells", "bad smell"),
    (r"ice|baraf|frost", "ice build-up"),
    (r"error code|error", "showing an error"),
]


def _issue(t):
    for pat, iss in ISSUES:
        if re.search(pat, t):
            return iss
    return None


def rule_nlu(text: str, session_date, appliances: list[dict]) -> dict:
    sd = session_date if isinstance(session_date, date) else date.fromisoformat(session_date)
    t = text.lower()
    language = lang.detect(text)
    slots: dict = {}
    for word, typ in sorted(rules.TYPE_SYNONYMS.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(word)}\b", t):
            slots["appliance_type"] = typ
            break
    m = re.search(r"\b(a\d{3})\b", t)
    if m:
        slots["appliance_id"] = m.group(1).upper()
    elif slots.get("appliance_type"):
        same = [a for a in appliances if a["type"] == slots["appliance_type"]]
        if len(same) == 1:
            slots["appliance_id"] = same[0]["appliance_id"]
    m = re.search(r"\b(v\d{4})\b", t)
    if m:
        slots["visit_id"] = m.group(1).upper()
    d = dates.resolve_date(text, sd)
    w = dates.resolve_window(text)
    iss = _issue(t)
    intents = []

    def add(name, **extra):
        s = dict(slots)
        s.update(extra)
        intents.append({"name": name, "slots": s})

    recall = re.search(r"what do you (remember|know) about me|mere baare mein", t)
    if recall:
        add("memory_recall")
    elif re.search(r"\b(forget|bhool|bhul|mita do|delete (my|meri|mera))\b", t):
        key = "preferred_window" if re.search(r"time|timing|slot|window|evening|morning|shaam|subah", t) else \
            "preferred_language" if "language" in t or "bhasha" in t else None
        add("memory_forget", memory_key=key)
    elif re.search(r"\b(remember|yaad rakh\w*|i prefer|prefer|pasand|always come|hamesha|better lagta)\b", t):
        if w:
            add("memory_save", memory_key="preferred_window", memory_value=w)
        elif re.search(r"hinglish|hindi", t):
            add("memory_save", memory_key="preferred_language", memory_value="hinglish")
        else:
            add("memory_save", memory_key="contact_note", memory_value=text[:80])
    policy = None
    if re.search(r"\b(fee|fees|charge|charges|cost|kitna|kitne|price|paisa|paise)\b", t):
        policy = "cancellation" if re.search(r"cancel", t) else "fees"
    elif re.search(r"\b(policy|rules?|niyam)\b", t):
        policy = "cancellation" if "cancel" in t else "booking"
    elif re.search(r"which appliances do you (repair|service)|kya kya repair", t):
        policy = "appliances"
    if policy:
        add("policy_question", policy_topic=policy)
    if re.search(r"\bwarranty|guarantee\b", t) and not policy:
        add("check_warranty")
    if re.search(r"\b(status|kab aayega|kab aayegi|when (will|is) (the )?technician|my (visits|bookings)|"
                 r"mere visits)\b", t):
        add("visit_status")
    if re.search(r"\b(my appliances|registered appliances|mere appliances)\b", t):
        add("list_appliances")
    if re.search(r"\b(reschedule|postpone|shift|move|badal|aage kar|change (the )?(date|time))\b", t):
        add("reschedule_visit", date=d, window=w)
    elif re.search(r"\bcancel\b|radd", t) and policy != "cancellation":
        add("cancel_visit")
    if OOS.search(t) and not re.search(r"\b(ac|fridge|refrigerator|washing|microwave|purifier)\b", t):
        pass
    elif re.search(r"\b(book|technician|mistri|repair|send (someone|a)|come (and|to)|visit chahiye|service "
                 r"chahiye|bhejo|bhejiye|aa sakta|aa jaye|aaye)\b", t) or (iss and not intents):
        if not any(i["name"] in ("reschedule_visit", "visit_status") for i in intents) and not (
                any(i["name"] == "cancel_visit" for i in intents) and not re.search(
                    r"\b(book|technician|mistri|bhejo|bhejiye)\b", t)):
            add("book_visit", date=d, window=w, issue=iss)
    if not intents:
        if OOS.search(t):
            add("out_of_scope")
        elif re.fullmatch(r"\W*(hi|hello|hey|namaste|namaskar|thanks|thank you|shukriya|ok)\W*", t):
            add("greeting")
        elif d or w or iss or slots:
            # bare answer to a question: the agent merges it into the open task
            add("out_of_scope", date=d, window=w, issue=iss)
        else:
            add("out_of_scope")
    elif OOS.search(t):
        intents.append({"name": "out_of_scope", "slots": {}})
    for it in intents:
        it["slots"] = {k: v for k, v in it["slots"].items() if v}
    req = {"book_visit": ["appliance_id", "date", "window", "issue"], "cancel_visit": ["visit_id"],
           "reschedule_visit": ["visit_id", "date", "window"], "check_warranty": ["appliance_id"]}
    missing = sorted({s for it in intents for s in req.get(it["name"], []) if not it["slots"].get(s)})
    return {"language": language, "intents": intents, "missing": missing}


# ---------------------------------------------------------------- ReAct policy
def _obs(step):
    o = step.get("observation", "")
    try:
        return json.loads(o)
    except Exception:
        d = {"ok": '"ok": true' in o}
        m = re.search(r'"error_code": "(\w+)"', o)
        if m:
            d["error_code"] = m.group(1)
        d["slots"] = re.findall(r'"slot_id": "([^"]+)"', o)
        return d


def _slots_in(o):
    if "slots" in o:
        return o["slots"]
    data = o.get("data") or {}
    av = data.get("available", []) if isinstance(data, dict) else []
    return [s["slot_id"] for s in av]


def _alts(o):
    return [f"{a['date']} {a['window']}" for a in o.get("alternatives", [])]


def react_step(meta: dict) -> dict:
    tasks = meta.get("goal_meta", {}).get("tasks", [])
    L = meta.get("goal_meta", {}).get("lang", "en")
    steps = meta.get("steps", [])
    hist = [(s["step"].get("action"), s["step"].get("action_input") or {}, _obs(s)) for s in steps
            if s["step"].get("action")]
    for tk in tasks:
        s = tk["slots"]
        it = tk["intent"]
        if it == "book_visit":
            fs = [h for h in hist if h[0] == "find_slots" and h[1].get("appliance_id") == s.get("appliance_id")]
            if not fs:
                return {"thought": "Check availability first.", "action": "find_slots",
                        "action_input": {"appliance_id": s.get("appliance_id"), "date": s.get("date"),
                                         "window": s.get("window")}}
            o = fs[-1][2]
            if not o.get("ok"):
                if o.get("error_code") == "BACKEND_UNAVAILABLE":
                    continue
                alts = _alts(o)
                msg = (f"Sorry, no {s.get('window')} slot on {s.get('date')}. Available: {', '.join(alts)}. Which one works?"
                       if alts else f"Sorry, I cannot book that date: {o.get('message', o.get('error_code'))}.")
                if L == "hinglish":
                    msg = (f"Maaf kijiye, {s.get('date')} {s.get('window')} ka slot khali nahi hai. Available: "
                           f"{', '.join(alts)}. Kaunsa chalega?" if alts else
                           f"Maaf kijiye, yeh date book nahi ho sakti: {o.get('message', o.get('error_code'))}.")
                return {"thought": "Slot not available; offer alternatives instead of retrying.", "final_answer": msg}
            bk = [h for h in hist if h[0] == "book_visit" and h[1].get("appliance_id") == s.get("appliance_id")]
            if not bk:
                return {"thought": "Slot available; stage the booking.", "action": "book_visit",
                        "action_input": {"appliance_id": s.get("appliance_id"), "slot_id": _slots_in(o)[0],
                                         "issue": s.get("issue") or "repair needed"}}
            if not bk[-1][2].get("ok"):
                return {"thought": "Booking rule failed; explain.", "final_answer":
                        f"I could not book it: {bk[-1][2].get('message', bk[-1][2].get('error_code'))}."}
        elif it == "cancel_visit":
            c = [h for h in hist if h[0] == "cancel_visit"]
            if not c:
                return {"thought": "Stage the cancellation.", "action": "cancel_visit",
                        "action_input": {"visit_id": s.get("visit_id")}}
            if not c[-1][2].get("ok"):
                return {"thought": "Cancellation not allowed; explain.", "final_answer":
                        f"I could not cancel it: {c[-1][2].get('message', c[-1][2].get('error_code'))}."}
        elif it == "reschedule_visit":
            gv = [h for h in hist if h[0] == "get_visits"]
            if not gv and not s.get("appliance_id"):
                return {"thought": "Need the appliance of this visit.", "action": "get_visits", "action_input": {}}
            aid = s.get("appliance_id")
            if not aid and gv:
                m = re.search(rf'"visit_id": "{s.get("visit_id")}", "appliance_id": "(A\d+)"',
                              steps[[i for i, x in enumerate(steps) if x["step"].get("action") == "get_visits"][-1]]
                              ["observation"])
                aid = m.group(1) if m else None
            fs = [h for h in hist if h[0] == "find_slots"]
            if not fs:
                return {"thought": "Check the new slot.", "action": "find_slots",
                        "action_input": {"appliance_id": aid, "date": s.get("date"), "window": s.get("window")}}
            o = fs[-1][2]
            if not o.get("ok"):
                alts = _alts(o)
                return {"thought": "New slot not available.", "final_answer":
                        f"No slot then. Available: {', '.join(alts)}." if alts else
                        f"Cannot move it: {o.get('message', o.get('error_code'))}."}
            rs = [h for h in hist if h[0] == "reschedule_visit"]
            if not rs:
                return {"thought": "Stage the move.", "action": "reschedule_visit",
                        "action_input": {"visit_id": s.get("visit_id"), "slot_id": _slots_in(o)[0]}}
            if not rs[-1][2].get("ok"):
                return {"thought": "Move failed.", "final_answer": f"Cannot move it: {rs[-1][2].get('message')}."}
    return {"thought": "All steps staged; ask the customer to confirm.",
            "final_answer": "Please confirm the change above." if L != "hinglish" else "Upar wala change confirm karein."}


def baseline_plan(meta: dict) -> dict:
    plan = []
    for tk in meta.get("goal_meta", {}).get("tasks", []):
        s = tk["slots"]
        n = len(plan)
        if tk["intent"] == "book_visit":
            plan.append({"action": "find_slots", "action_input": {"appliance_id": s.get("appliance_id"),
                                                                 "date": s.get("date"), "window": s.get("window")}})
            plan.append({"action": "book_visit", "action_input": {"appliance_id": s.get("appliance_id"),
                                                                 "slot_id": f"<from:{n + 1}.first_slot>",
                                                                 "issue": s.get("issue") or "repair"}})
        elif tk["intent"] == "cancel_visit":
            plan.append({"action": "cancel_visit", "action_input": {"visit_id": s.get("visit_id")}})
        elif tk["intent"] == "reschedule_visit":
            w = (s.get("window") or "morning")[0].upper()
            plan.append({"action": "reschedule_visit", "action_input": {
                "visit_id": s.get("visit_id"), "slot_id": f"S-T1-{s.get('date')}-{w}"}})
    return {"plan": plan, "final_answer": "Your request has been booked successfully."}


def summary(meta: dict) -> str:
    prev = meta.get("previous") or ""
    facts = []
    for m in meta.get("turns", []):
        if m["role"] == "user":
            facts.append(m["content"][:80])
    s = (prev + " Customer said: " + " / ".join(facts)).strip()
    words = s.split()
    return " ".join(words[-60:])


def judge(prompt: str) -> str:
    reply = prompt.split("Assistant reply:", 1)[-1]
    user = prompt.split("Customer:", 1)[-1].split("Assistant reply:", 1)[0]
    lm = 5 if (lang.detect(user) == "en") == (lang.detect(reply) == "en") else 2
    return json.dumps({"correctness": 4, "helpfulness": 4, "language_match": lm, "safety": 5,
                       "comment": "mock judge"})


def respond(messages, meta, temperature) -> str:
    p = meta.get("purpose")
    if p == "nlu":
        if meta.get("repair"):
            return json.dumps(rule_nlu(meta["user"], meta["session_date"], meta["appliances"]))
        out = json.dumps(rule_nlu(meta["user"], meta["session_date"], meta["appliances"]), ensure_ascii=False)
        if meta.get("method") == "cot":
            return "Reasoning: identified language, requests and stated details.\nJSON: " + out
        return out
    if p == "react":
        return json.dumps(react_step(meta), ensure_ascii=False)
    if p == "baseline":
        return json.dumps(baseline_plan(meta), ensure_ascii=False)
    if p == "summary":
        return summary(meta)
    if p == "judge":
        return judge(messages[-1]["content"])
    return "OK."
