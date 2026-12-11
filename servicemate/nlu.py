"""Understanding each turn: structured (JSON) output, checking and recovery.

Task 2b: TurnUnderstanding is the structured output; three prompting methods
          (zero_shot, few_shot, cot) are selectable via SM_NLU_METHOD.
Task 2c: every model output is checked in code for FORMAT (JSON + pydantic
          schema) and BUSINESS RULES (dates, ownership, supported types). 
          Recovery ladder: local repair -> one re-ask with the error list ->
          rule-based fallback parser. Each step is logged.
Task 6:   Hinglish glosses are injected (lang.py) and dates are grounded in
          code (dates.py, own improvement).
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from . import config, dates, lang, llm, logger, rules

INTENTS = ["book_visit", "cancel_visit", "reschedule_visit", "check_warranty", "visit_status",
           "list_appliances", "policy_question", "memory_save", "memory_forget", "memory_recall",
           "greeting", "out_of_scope"]
IntentName = Literal["book_visit", "cancel_visit", "reschedule_visit", "check_warranty", "visit_status",
                     "list_appliances", "policy_question", "memory_save", "memory_forget", "memory_recall",
                     "greeting", "out_of_scope"]

# slots each intent needs before we can act (checked in code, not by the LLM)
REQUIRED = {
    "book_visit": ["appliance_id", "date", "window", "issue"],
    "cancel_visit": ["visit_id"],
    "reschedule_visit": ["visit_id", "date", "window"],
    "check_warranty": ["appliance_id"],
    "policy_question": ["policy_topic"],
}
SLOT_NAMES = ["appliance_id", "appliance_type", "date", "window", "visit_id", "issue", "policy_topic",
              "memory_key", "memory_value"]

INTENT_SYNONYMS = {"book": "book_visit", "booking": "book_visit", "book_technician": "book_visit",
                   "schedule_visit": "book_visit", "cancel": "cancel_visit", "cancel_booking": "cancel_visit",
                   "reschedule": "reschedule_visit", "warranty": "check_warranty",
                   "warranty_check": "check_warranty", "status": "visit_status", "get_visits": "visit_status",
                   "policy": "policy_question", "faq": "policy_question", "forget": "memory_forget",
                   "remember": "memory_save", "recall": "memory_recall", "hello": "greeting",
                   "oos": "out_of_scope", "other": "out_of_scope", "unknown": "out_of_scope"}


class Slots(BaseModel):
    model_config = {"extra": "ignore"}
    appliance_id: Optional[str] = None
    appliance_type: Optional[str] = None
    date: Optional[str] = None
    window: Optional[Literal["morning", "afternoon", "evening"]] = None
    visit_id: Optional[str] = None
    issue: Optional[str] = None
    policy_topic: Optional[Literal["fees", "cancellation", "booking", "warranty", "appliances"]] = None
    memory_key: Optional[str] = None
    memory_value: Optional[str] = None

    @field_validator("date")
    @classmethod
    def _iso(cls, v):
        if v is None:
            return v
        date.fromisoformat(v)
        return v


class Intent(BaseModel):
    model_config = {"extra": "ignore"}
    name: IntentName
    slots: Slots = Field(default_factory=Slots)


class TurnUnderstanding(BaseModel):
    model_config = {"extra": "ignore"}
    language: Literal["en", "hinglish", "hi"] = "en"
    intents: list[Intent] = Field(min_length=1)
    missing: list[str] = Field(default_factory=list)


PROMPT_FILES = {"zero_shot": "nlu_zero_shot.txt", "few_shot": "nlu_few_shot.txt", "cot": "nlu_cot.txt"}


def _load(name):
    return (Path(config.CFG.prompts_dir) / name).read_text(encoding="utf-8")


def build_prompt(text: str, ctx, appliances: list[dict], task_state: dict, method: str,
                 hinglish: bool) -> list[dict]:
    d = ctx.session_date
    hints = lang.gloss(text) if hinglish else []
    appl = "; ".join(f"{a['appliance_id']}={a['type']}" for a in appliances) or "none"
    sys = _load(PROMPT_FILES[method]).format(
        session_date=d.isoformat(), weekday=d.strftime("%A"), appliances=appl,
        intents=", ".join(INTENTS),
        task_state=json.dumps(task_state, ensure_ascii=False) if task_state else "none")
    user = text if not hints else f"{text}\n\n[Hinglish hints: {'; '.join(hints)}]"
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


# ------------------------------------------------------------------ checks
def local_repair(obj):
    """Cheap fixes for common model mistakes before schema validation."""
    if not isinstance(obj, dict):
        return obj
    if "intents" not in obj and "intent" in obj:
        obj["intents"] = [{"name": obj.pop("intent"), "slots": obj.pop("slots", {})}]
    ints = obj.get("intents") or []
    if isinstance(ints, dict):
        ints = [ints]
    fixed = []
    for it in ints:
        if isinstance(it, str):
            it = {"name": it, "slots": {}}
        if not isinstance(it, dict):
            continue
        name = str(it.get("name") or it.get("intent") or "").strip().lower()
        it["name"] = INTENT_SYNONYMS.get(name, name)
        sl = it.get("slots") or {}
        if not isinstance(sl, dict):
            sl = {}
        for k in list(sl):
            if sl[k] in ("", "null", "None", "unknown", "N/A", []):
                sl[k] = None
        if isinstance(sl.get("window"), str):
            sl["window"] = dates.WINDOW_WORDS.get(sl["window"].lower(), sl["window"].lower())
        if isinstance(sl.get("appliance_type"), str):
            sl["appliance_type"] = rules.TYPE_SYNONYMS.get(sl["appliance_type"].lower(),
                                                           sl["appliance_type"].lower())
        if isinstance(sl.get("appliance_id"), str):
            sl["appliance_id"] = sl["appliance_id"].upper()
        if isinstance(sl.get("visit_id"), str):
            sl["visit_id"] = sl["visit_id"].upper()
        it["slots"] = sl
        fixed.append(it)
    obj["intents"] = fixed
    if obj.get("language") not in ("en", "hinglish", "hi"):
        obj["language"] = "en"
    return obj


def business_checks(tu: TurnUnderstanding, ctx, appliances, visit_ids, user_text,
                    rejected: dict | None = None) -> list[str]:
    """Rule checks on a schema-valid output. Offending slots are cleared (so the
    assistant asks again), rejected ids are reported to the agent (so it never
    silently substitutes another record) and problems are returned for logging."""
    problems = []
    rejected = {} if rejected is None else rejected
    own = {a["appliance_id"] for a in appliances}
    for it in tu.intents:
        s = it.slots
        if s.appliance_id and s.appliance_id not in own:
            problems.append(f"appliance {s.appliance_id} not on this account")
            rejected["appliance_id"] = s.appliance_id
            s.appliance_id = None
        if s.visit_id and s.visit_id not in visit_ids:
            problems.append(f"visit {s.visit_id} not on this account")
            rejected["visit_id"] = s.visit_id
            s.visit_id = None
        if s.appliance_type and s.appliance_type not in rules.SUPPORTED_TYPES:
            problems.append(f"unsupported appliance type {s.appliance_type}")
        if s.date and it.name in ("book_visit", "reschedule_visit"):
            if date.fromisoformat(s.date) < ctx.session_date:
                problems.append(f"date {s.date} is in the past")
                s.date = None
        if s.issue and s.issue.lower() not in user_text.lower() and len(s.issue) > 120:
            s.issue = s.issue[:120]
    return problems


def ground_dates(tu: TurnUnderstanding, ctx, user_text) -> list[dict]:
    """Own improvement: resolve relative dates/windows in code and override the
    LLM value when they disagree. Returns the overrides made (logged)."""
    changes = []
    # if the message has several date expressions ("move my 8th visit to the 10th")
    # we only fill an empty slot; with one unambiguous expression we override.
    segs = re.split(r"\bto\b|\bse\b|,|\band\b|\binstead\b|\baur\b", user_text, flags=re.I)
    found = {x for x in (dates.resolve_date(s, ctx.session_date) for s in segs) if x}
    rd = dates.resolve_date(user_text, ctx.session_date)
    ambiguous = len(found) > 1
    if ambiguous:
        rd = sorted(found)[-1]  # target date is normally the later one
    rw = dates.resolve_window(user_text)
    for it in tu.intents:
        if it.name not in ("book_visit", "reschedule_visit"):
            continue
        if ambiguous and it.slots.date:
            continue
        if rd and it.slots.date != rd:
            changes.append({"slot": "date", "llm": it.slots.date, "grounded": rd})
            it.slots.date = rd
        if rw and it.slots.window != rw:
            changes.append({"slot": "window", "llm": it.slots.window, "grounded": rw})
            it.slots.window = rw
    return changes


def _parse(text):
    obj = llm.extract_json(text)
    obj = local_repair(obj)
    return TurnUnderstanding.model_validate(obj)


def understand(text: str, ctx, appliances: list[dict], visit_ids: set[str], task_state: dict,
               method: str | None = None) -> tuple[TurnUnderstanding, dict]:
    cfg = config.CFG
    method = method or cfg.nlu_method
    language = lang.detect(text)
    msgs = build_prompt(text, ctx, appliances, task_state, method, cfg.hinglish_support)
    meta = {"purpose": "nlu", "user": text, "session_date": ctx.session_date.isoformat(),
            "appliances": appliances, "method": method}
    max_tok = cfg.max_new_tokens_nlu + (200 if method == "cot" else 0)
    info = {"method": method, "language_detected": language, "valid_first": False, "repaired_by": None,
            "llm_calls": 0, "tokens": 0, "errors": []}
    tu = None
    try:
        r = llm.chat(msgs, purpose="nlu", temperature=cfg.temp_nlu, max_tokens=max_tok, meta=meta,
                     method=method)
        info["llm_calls"] += 1
        info["tokens"] += r.prompt_tokens + r.completion_tokens
        raw = r.text
        try:
            tu = _parse(raw)
            info["valid_first"] = True
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            info["errors"].append(f"format: {str(e)[:200]}")
            # recovery step 2: re-ask once, showing the error
            fix = msgs + [{"role": "assistant", "content": raw},
                          {"role": "user", "content": "Your reply was not valid. Error: " + str(e)[:300] +
                           "\nReturn ONLY the corrected JSON object, nothing else."}]
            r2 = llm.chat(fix, purpose="nlu_repair", temperature=0.0, max_tokens=cfg.max_new_tokens_nlu,
                          meta={**meta, "repair": True}, method=method)
            info["llm_calls"] += 1
            info["tokens"] += r2.prompt_tokens + r2.completion_tokens
            try:
                tu = _parse(r2.text)
                info["repaired_by"] = "reask"
            except (ValueError, ValidationError, json.JSONDecodeError) as e2:
                info["errors"].append(f"format after re-ask: {str(e2)[:200]}")
    except RuntimeError as e:
        info["errors"].append(f"llm error: {e}")
    if tu is None:
        # recovery step 3: deterministic fallback parser (never crash, ask if unsure)
        from .mock_llm import rule_nlu
        tu = TurnUnderstanding.model_validate(local_repair(rule_nlu(text, ctx.session_date, appliances)))
        info["repaired_by"] = "fallback_rules"
    if cfg.hinglish_support:
        tu.language = language if language != "en" or tu.language == "en" else tu.language
    info["rejected"] = {}
    # ids typed by the customer that the model may have dropped are checked too
    for m in re.findall(r"\b([AV]\d{3,4})\b", text.upper()):
        if m.startswith("V") and m not in visit_ids:
            info["rejected"]["visit_id"] = m
        if m.startswith("A") and m not in {a["appliance_id"] for a in appliances}:
            info["rejected"]["appliance_id"] = m
    probs = business_checks(tu, ctx, appliances, visit_ids, text, info["rejected"])
    info["business_problems"] = probs
    info["date_overrides"] = ground_dates(tu, ctx, text) if cfg.date_grounding else []
    logger.log("nlu_check", method=method, valid_first=info["valid_first"], repaired_by=info["repaired_by"],
               format_errors=info["errors"], business_problems=probs, date_overrides=info["date_overrides"],
               language=tu.language, language_detected=language,
               intents=[i.name for i in tu.intents], output=tu.model_dump(exclude_none=True))
    return tu, info


def missing_slots(intent: str, slots: dict) -> list[str]:
    return [s for s in REQUIRED.get(intent, []) if not slots.get(s)]
