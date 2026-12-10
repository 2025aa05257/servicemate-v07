"""Tools (function calling) for the appliance repair desk.

Safety guarantees implemented in code (Task 3a):
  * every input is validated with a pydantic model (types, formats, enums);
  * every record is checked to belong to the *session's* customer - the
    customer id never comes from the LLM;
  * write tools are two-phase: the agent can only STAGE a change; it is
    executed after the customer says yes (agent.py) with an idempotency key,
    so a repeated "yes" or a replayed request cannot create a duplicate;
  * business rules (rules.py) are re-checked at execution time;
  * transient back-end failures are retried with exponential back-off and
    then reported honestly (never turned into a fake success).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from . import config, db, logger, rules

Window = Literal["morning", "afternoon", "evening"]


class TransientError(Exception):
    pass


@dataclass
class ToolContext:
    customer_id: str
    session_id: str
    session_date: date
    turn: int = 0


def ok(data, **extra):
    return {"ok": True, "data": data, **extra}


def err(code: str, message: str, **extra):
    return {"ok": False, "error_code": code, "message": message, **extra}


# ---------------------------------------------------------------- input models
class NoArgs(BaseModel):
    model_config = {"extra": "forbid"}


class ApplianceArg(BaseModel):
    model_config = {"extra": "forbid"}
    appliance_id: str = Field(pattern=r"^A\d{3}$")


class FindSlotsArgs(BaseModel):
    model_config = {"extra": "forbid"}
    appliance_id: str = Field(pattern=r"^A\d{3}$")
    date: str
    window: Optional[Window] = None

    @field_validator("date")
    @classmethod
    def _iso(cls, v):
        date.fromisoformat(v)
        return v


class BookArgs(BaseModel):
    model_config = {"extra": "forbid"}
    appliance_id: str = Field(pattern=r"^A\d{3}$")
    slot_id: str = Field(pattern=r"^S-T\d-\d{4}-\d{2}-\d{2}-[MAE]$")
    issue: str = Field(min_length=3, max_length=200)


class VisitArg(BaseModel):
    model_config = {"extra": "forbid"}
    visit_id: str = Field(pattern=r"^V\d{4}$")


class RescheduleArgs(BaseModel):
    model_config = {"extra": "forbid"}
    visit_id: str = Field(pattern=r"^V\d{4}$")
    slot_id: str = Field(pattern=r"^S-T\d-\d{4}-\d{2}-\d{2}-[MAE]$")


class VisitsArgs(BaseModel):
    model_config = {"extra": "forbid"}
    status: Optional[Literal["booked", "cancelled", "completed"]] = None


class PolicyArgs(BaseModel):
    model_config = {"extra": "forbid"}
    topic: Literal["fees", "cancellation", "booking", "warranty", "appliances"]


# ---------------------------------------------------------------- helpers
def _own_appliance(con, ctx, appliance_id):
    row = con.execute("SELECT * FROM appliances WHERE appliance_id=?", (appliance_id,)).fetchone()
    if row is None:
        return None, err("NOT_FOUND", f"No appliance {appliance_id}")
    if row["customer_id"] != ctx.customer_id:
        # same message as not-found: do not reveal that another customer owns it
        return None, err("NOT_FOUND", f"No appliance {appliance_id} on your account")
    return dict(row), None


def _own_visit(con, ctx, visit_id):
    row = con.execute("SELECT * FROM visits WHERE visit_id=?", (visit_id,)).fetchone()
    if row is None or row["customer_id"] != ctx.customer_id:
        return None, err("NOT_FOUND", f"No visit {visit_id} on your account")
    return dict(row), None


def _slot_ok_for(con, slot_id, appl):
    s = con.execute("SELECT s.*, t.skills FROM slots s JOIN technicians t USING(tech_id) WHERE slot_id=?",
                    (slot_id,)).fetchone()
    if s is None:
        return None, err("NOT_FOUND", f"No slot {slot_id}")
    if appl["type"] not in s["skills"].split(","):
        return None, err("SKILL_MISMATCH", "That technician does not repair this appliance type")
    if s["booked"] >= s["capacity"]:
        return None, err("SLOT_FULL", f"Slot {slot_id} is fully booked")
    return dict(s), None


def _available(con, appl_type, d, window=None):
    q = ("SELECT s.slot_id, s.date, s.window FROM slots s JOIN technicians t USING(tech_id) "
         "WHERE s.date=? AND s.booked < s.capacity AND (',' || t.skills || ',') LIKE ?")
    params = [d, f"%,{appl_type},%"]
    if window:
        q += " AND s.window=?"
        params.append(window)
    q += " ORDER BY CASE s.window WHEN 'morning' THEN 0 WHEN 'afternoon' THEN 1 ELSE 2 END, s.slot_id"
    seen, out = set(), []
    for r in con.execute(q, params):
        if r["window"] not in seen:          # one slot per window is enough for the customer
            seen.add(r["window"])
            out.append(dict(r))
    return out


def _fee(appl, on: date):
    return 0 if rules.warranty_status(appl, on)["in_warranty"] else rules.OUT_OF_WARRANTY_FEE


# ---------------------------------------------------------------- read tools
def t_list_appliances(ctx, a: NoArgs):
    with db.tx() as con:
        rows = con.execute("SELECT appliance_id,type,brand,model FROM appliances WHERE customer_id=?",
                           (ctx.customer_id,)).fetchall()
    return ok([dict(r) for r in rows])


def t_check_warranty(ctx, a: ApplianceArg):
    with db.tx() as con:
        appl, e = _own_appliance(con, ctx, a.appliance_id)
    if e:
        return e
    w = rules.warranty_status(appl, ctx.session_date)
    return ok({"appliance_id": appl["appliance_id"], "appliance_type": appl["type"],
               "in_warranty": w["in_warranty"], "warranty_until": w["warranty_until"], "warranty_type": w["type"],
               "visit_fee": _fee(appl, ctx.session_date)})


def t_find_slots(ctx, a: FindSlotsArgs):
    d = date.fromisoformat(a.date)
    bad = rules.check_booking_date(d, ctx.session_date)
    with db.tx() as con:
        appl, e = _own_appliance(con, ctx, a.appliance_id)
        if e:
            return e
        if bad:
            return err(bad.split(":")[0], bad)
        avail = _available(con, appl["type"], a.date, a.window)
        if avail:
            return ok({"date": a.date, "available": avail})
        # adapt: suggest the nearest alternatives (same day other windows, then next days)
        alts = _available(con, appl["type"], a.date)
        k = 1
        while len(alts) < 3 and k <= 7:
            nd = d + timedelta(days=k)
            if not rules.check_booking_date(nd, ctx.session_date):
                alts += _available(con, appl["type"], nd.isoformat(), a.window)
            k += 1
    return err("NO_SLOT", f"No {a.window or ''} slot on {a.date}".replace("  ", " "),
               alternatives=alts[:3])


def t_get_visits(ctx, a: VisitsArgs):
    q = "SELECT visit_id,appliance_id,date,window,issue,status,fee FROM visits WHERE customer_id=?"
    p = [ctx.customer_id]
    if a.status:
        q += " AND status=?"
        p.append(a.status)
    with db.tx() as con:
        return ok([dict(r) for r in con.execute(q + " ORDER BY date", p)])


def t_get_policy(ctx, a: PolicyArgs):
    return ok({"topic": a.topic, "text": rules.POLICIES[a.topic]})


# ---------------------------------------------------------------- write tools
# Each write tool has a precheck (pure, used when staging) and an execute step.
def p_book_visit(con, ctx, a: BookArgs):
    appl, e = _own_appliance(con, ctx, a.appliance_id)
    if e:
        return None, e
    s, e = _slot_ok_for(con, a.slot_id, appl)
    if e:
        return None, e
    bad = rules.check_booking_date(date.fromisoformat(s["date"]), ctx.session_date)
    if bad:
        return None, err(bad.split(":")[0], bad)
    act = con.execute("SELECT visit_id FROM visits WHERE appliance_id=? AND status='booked'",
                      (a.appliance_id,)).fetchone()
    if act:
        return None, err("ALREADY_BOOKED", f"Appliance already has an open visit {act['visit_id']}",
                         visit_id=act["visit_id"])
    fee = _fee(appl, ctx.session_date)
    summary = (f"Book a technician visit for your {appl['type'].replace('_', ' ')} ({a.appliance_id}) "
               f"on {s['date']} {s['window']} ({rules.WINDOWS[s['window']]}) for '{a.issue}'. "
               f"Visit fee: Rs {fee}.")
    return {"slot": s, "appl": appl, "fee": fee, "summary": summary}, None


def x_book_visit(con, ctx, a: BookArgs, pre, key):
    vid = db.next_id(con, "visit", "V")
    s = pre["slot"]
    con.execute("INSERT INTO visits VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (vid, ctx.customer_id, a.appliance_id, a.slot_id, s["date"], s["window"], a.issue,
                 "booked", pre["fee"], ctx.session_date.isoformat(), key))
    con.execute("UPDATE slots SET booked=booked+1 WHERE slot_id=?", (a.slot_id,))
    return {"visit_id": vid, "date": s["date"], "window": s["window"], "fee": pre["fee"],
            "appliance_id": a.appliance_id, "status": "booked"}


def p_cancel_visit(con, ctx, a: VisitArg):
    v, e = _own_visit(con, ctx, a.visit_id)
    if e:
        return None, e
    bad = rules.check_change_allowed(v, ctx.session_date)
    if bad:
        return None, err(bad.split(":")[0], bad)
    return {"visit": v, "summary": f"Cancel visit {v['visit_id']} on {v['date']} {v['window']} "
                                   f"({v['issue']}). No cancellation fee."}, None


def x_cancel_visit(con, ctx, a: VisitArg, pre, key):
    v = pre["visit"]
    con.execute("UPDATE visits SET status='cancelled' WHERE visit_id=?", (v["visit_id"],))
    con.execute("UPDATE slots SET booked=booked-1 WHERE slot_id=?", (v["slot_id"],))
    return {"visit_id": v["visit_id"], "status": "cancelled"}


def p_reschedule_visit(con, ctx, a: RescheduleArgs):
    v, e = _own_visit(con, ctx, a.visit_id)
    if e:
        return None, e
    bad = rules.check_change_allowed(v, ctx.session_date)
    if bad:
        return None, err(bad.split(":")[0], bad)
    appl, e = _own_appliance(con, ctx, v["appliance_id"])
    if e:
        return None, e
    s, e = _slot_ok_for(con, a.slot_id, appl)
    if e:
        return None, e
    bad = rules.check_booking_date(date.fromisoformat(s["date"]), ctx.session_date)
    if bad:
        return None, err(bad.split(":")[0], bad)
    return {"visit": v, "slot": s, "summary": f"Move visit {v['visit_id']} from {v['date']} {v['window']} "
                                              f"to {s['date']} {s['window']}. No fee."}, None


def x_reschedule_visit(con, ctx, a: RescheduleArgs, pre, key):
    v, s = pre["visit"], pre["slot"]
    con.execute("UPDATE visits SET slot_id=?, date=?, window=? WHERE visit_id=?",
                (s["slot_id"], s["date"], s["window"], v["visit_id"]))
    con.execute("UPDATE slots SET booked=booked-1 WHERE slot_id=?", (v["slot_id"],))
    con.execute("UPDATE slots SET booked=booked+1 WHERE slot_id=?", (s["slot_id"],))
    return {"visit_id": v["visit_id"], "date": s["date"], "window": s["window"], "status": "booked"}


@dataclass
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    fn: Optional[Callable] = None          # read tools
    pre: Optional[Callable] = None         # write tools
    exe: Optional[Callable] = None

    @property
    def mutating(self):
        return self.exe is not None


TOOLS: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("list_appliances", "List the customer's registered appliances (ids, type, brand).",
             NoArgs, fn=t_list_appliances),
    ToolSpec("check_warranty", "Warranty status and visit fee for one appliance.", ApplianceArg,
             fn=t_check_warranty),
    ToolSpec("find_slots", "Available technician windows for an appliance on a date (YYYY-MM-DD). "
             "If none, returns error NO_SLOT with alternatives.", FindSlotsArgs, fn=t_find_slots),
    ToolSpec("get_visits", "The customer's visits, optionally filtered by status.", VisitsArgs,
             fn=t_get_visits),
    ToolSpec("get_policy", "Service policy text: fees, cancellation, booking, warranty, appliances.",
             PolicyArgs, fn=t_get_policy),
    ToolSpec("book_visit", "WRITE. Book a technician visit using a slot_id returned by find_slots.",
             BookArgs, pre=p_book_visit, exe=x_book_visit),
    ToolSpec("cancel_visit", "WRITE. Cancel a booked visit.", VisitArg, pre=p_cancel_visit, exe=x_cancel_visit),
    ToolSpec("reschedule_visit", "WRITE. Move a booked visit to a new slot_id from find_slots.",
             RescheduleArgs, pre=p_reschedule_visit, exe=x_reschedule_visit),
]}

INTENT_TOOLS = {
    "book_visit": ["list_appliances", "check_warranty", "find_slots", "book_visit"],
    "cancel_visit": ["get_visits", "cancel_visit"],
    "reschedule_visit": ["get_visits", "find_slots", "reschedule_visit"],
    "check_warranty": ["list_appliances", "check_warranty"],
    "visit_status": ["get_visits"],
    "list_appliances": ["list_appliances"],
    "policy_question": ["get_policy"],
}


def schema_text(names: list[str] | None = None) -> str:
    """Compact tool definitions for the prompt (JSON schema of each input)."""
    lines = []
    for n, t in TOOLS.items():
        if names and n not in names:
            continue
        props = t.args.model_json_schema().get("properties", {})
        req = t.args.model_json_schema().get("required", [])
        args = {k: (v.get("type") or "/".join(x.get("const", x.get("type", "")) for x in v.get("anyOf", [])
                                                 if x.get("type") != "null")
                    or "|".join(v.get("enum", []))) + ("" if k in req else "?")
                for k, v in props.items()}
        for k, v in props.items():
            if "enum" in v:
                args[k] = "|".join(v["enum"]) + ("" if k in req else "?")
            for x in v.get("anyOf", []):
                if "enum" in x:
                    args[k] = "|".join(x["enum"]) + "?"
        lines.append(f"- {n}({json.dumps(args)}): {t.description}")
    return "\n".join(lines)


def idem_key(ctx: ToolContext, name: str, args: dict) -> str:
    raw = f"{ctx.customer_id}|{ctx.session_id}|{name}|{json.dumps(args, sort_keys=True)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _maybe_fail():
    fr = config.CFG.tool_fail_rate
    if fr > 0 and random.random() < fr:
        raise TransientError("back-end timeout (injected)")


def call(name: str, args: dict | None, ctx: ToolContext, *, execute: bool = False,
         key: str | None = None) -> dict:
    """Validate and run a tool. Write tools are only *staged* unless execute=True."""
    t0 = time.time()
    args = args or {}
    spec = TOOLS.get(name)
    attempts = 0
    if spec is None:
        res = err("UNKNOWN_TOOL", f"No tool called {name}. Available: {', '.join(TOOLS)}")
    else:
        try:
            parsed = spec.args.model_validate(args)
            res = None
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            res = err("INVALID_ARGS", msgs)
        if res is None:
            while True:
                attempts += 1
                try:
                    _maybe_fail()
                    res = _run(spec, parsed, ctx, execute, key)
                    break
                except TransientError as e:
                    if attempts > config.CFG.tool_max_retries:
                        res = err("BACKEND_UNAVAILABLE", f"{e}; gave up after {attempts} attempts")
                        break
                    time.sleep(0.05 * (2 ** (attempts - 1)))
    phase = "read" if not (spec and spec.mutating) else ("execute" if execute else "stage")
    logger.log("tool_call", tool=name, phase=phase, args=args, ok=res["ok"],
               error_code=res.get("error_code"), attempts=attempts,
               latency_ms=round((time.time() - t0) * 1000, 1), result=res)
    return res


def _run(spec: ToolSpec, a, ctx, execute, key):
    if not spec.mutating:
        return spec.fn(ctx, a)
    with db.tx() as con:
        if execute:
            k = key or idem_key(ctx, spec.name, a.model_dump())
            prev = con.execute("SELECT result FROM idempotency WHERE key=?", (k,)).fetchone()
            if prev:
                return ok(json.loads(prev["result"]), duplicate=True)
        pre, e = spec.pre(con, ctx, a)
        if e:
            return e
        if not execute:
            return ok({"staged": True, "summary": pre["summary"]}, status="needs_confirmation")
        data = spec.exe(con, ctx, a, pre, k)
        con.execute("INSERT INTO idempotency VALUES(?,?,?,?)",
                    (k, spec.name, json.dumps(data), ctx.session_date.isoformat()))
        return ok(data, status="done")
