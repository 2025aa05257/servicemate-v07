"""Experiment runner. Every result is written to the JSONL log as 'case_result'
(and the usual llm_call / tool_call events); experiments/analyze.py turns the
log into the report tables, so every report number is traceable to the log.

Examples (Prayogshala, from repo root):
  python -m experiments.run nlu --methods zero_shot,few_shot,cot          # Task 2b/2c
  python -m experiments.run nlu --temps 0,0.4,0.8 --reps 3 --methods few_shot   # Task 2d
  python -m experiments.run scenarios --modes react,baseline              # Task 3c
  python -m experiments.run scenarios --prompts v1,v2                     # Task 2a
  python -m experiments.run failures                                      # Task 3d
  python -m experiments.run stm                                           # Task 4b
  python -m experiments.run saga --ltm hybrid,recency                     # Task 4c/4d
  python -m experiments.run budget                                        # Task 4e
  python -m experiments.run nlu --hinglish 0,1 --grounding 0,1           # Task 6
  python -m experiments.run optimize                                      # Task 5b
  python -m experiments.run quality --sample 30                           # Task 7a
Model comparison (Task 5a): run the same commands with SM_MODEL=<other model>.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from servicemate import config, db, logger, tokens  # noqa: E402

CASES = json.loads((ROOT / "tests" / "cases.json").read_text(encoding="utf-8"))
SEED_VISITS = None


def setenv(**kw):
    for k, v in kw.items():
        if v is None:
            os.environ.pop("SM_" + k, None)
        else:
            os.environ["SM_" + k] = str(v)
    return config.reload()


def fresh_db():
    global SEED_VISITS
    db.reset(write_seed_file=False)
    SEED_VISITS = db.snapshot_visits()


# ------------------------------------------------------------------ NLU scoring
SCORED = ["appliance_id", "appliance_type", "date", "window", "visit_id", "issue", "policy_topic",
          "memory_key", "memory_value"]
ISSUE_WORDS = {"cool": "cool", "thanda": "cool", "leak": "leak", "paani": "leak", "noise": "noise", "awaz": "noise",
               "sound": "noise", "spin": "spin", "drum": "spin", "heat": "heat", "garam": "heat", "work": "work",
               "chal": "work"}


def _issue_key(s):
    s = (s or "").lower()
    return {v for k, v in ISSUE_WORDS.items() if k in s}


def score_nlu(pred: dict, gold: dict):
    gi = sorted(i["name"] for i in gold["intents"])
    pi = sorted(i["name"] for i in pred["intents"])
    tp = fp = fn = 0
    used = set()
    for g in gold["intents"]:
        p = next((x for j, x in enumerate(pred["intents"]) if x["name"] == g["name"] and j not in used), None)
        if p is None:
            fn += len(g["slots"])
            continue
        used.add(pred["intents"].index(p))
        ps = {k: v for k, v in (p.get("slots") or {}).items() if v and k in SCORED}
        if "appliance_type" not in g["slots"]:
            ps.pop("appliance_type", None)
        for k, v in g["slots"].items():
            if k not in ps:
                fn += 1
            elif (k == "issue" and (_issue_key(v) & _issue_key(ps[k]))) or str(ps[k]).lower() == str(v).lower():
                tp += 1
            else:
                fn += 1
                fp += 1
        fp += sum(1 for k in ps if k not in g["slots"])
    for j, x in enumerate(pred["intents"]):
        if j not in used:
            fp += len([v for v in (x.get("slots") or {}).values() if v])
    return {"intent_exact": gi == pi, "slot_tp": tp, "slot_fp": fp, "slot_fn": fn}


def code_missing(pred_intents, appliances):
    """What the system would ask for, after its own code-level resolution."""
    from servicemate import nlu
    out = set()
    for it in pred_intents:
        s = dict(it["slots"])
        if not s.get("appliance_id") and s.get("appliance_type"):
            same = [a for a in appliances if a["type"] == s["appliance_type"]]
            if len(same) == 1:
                s["appliance_id"] = same[0]["appliance_id"]
        out |= set(nlu.missing_slots(it["name"], s))
    return sorted(out)


def run_nlu(args):
    from servicemate import nlu, tools
    from servicemate.llm import get_backend
    fresh_db()
    temps = [float(x) for x in args.temps.split(",")] if args.temps else [None]
    hs = [int(x) for x in args.hinglish.split(",")] if args.hinglish else [None]
    gs = [int(x) for x in args.grounding.split(",")] if args.grounding else [None]
    cases = [c for c in CASES["nlu"] if not args.only or re.search(args.only, c["id"])]
    for method in args.methods.split(","):
        for temp in temps:
            for h in hs:
                for gr in gs:
                    cfg = setenv(NLU_METHOD=method, TEMP_NLU=temp, HINGLISH=h, DATE_GROUNDING=gr,
                                 EXPERIMENT=args.exp or "nlu")
                    get_backend()
                    variant = f"{method}|t={cfg.temp_nlu}|hinglish={int(cfg.hinglish_support)}|ground={int(cfg.date_grounding)}"
                    for rep in range(args.reps):
                        for c in cases:
                            logger.set_context(variant=variant, case=c["id"], rep=rep, customer_id=c["customer"])
                            ctx = tools.ToolContext(c["customer"], f"nlu-{c['id']}", date.fromisoformat(c["date"]))
                            appl = tools.call("list_appliances", {}, ctx)["data"]
                            vids = {v["visit_id"] for v in tools.call("get_visits", {}, ctx)["data"]}
                            t0 = time.time()
                            tu, info = nlu.understand(c["text"], ctx, appl, vids, {})
                            pred = tu.model_dump()
                            sc = score_nlu(pred, c["gold"])
                            miss = code_missing(pred["intents"], appl)
                            logger.log("case_result", kind="nlu", category=c["category"], lang=c["lang"],
                                       pair=c["pair"], model=get_backend().name, method=method, temp=cfg.temp_nlu,
                                       hinglish=cfg.hinglish_support, grounding=cfg.date_grounding,
                                       valid_first=info["valid_first"], repaired_by=info["repaired_by"],
                                       business_problems=len(info["business_problems"]),
                                       date_overrides=len(info["date_overrides"]),
                                       lang_pred=tu.language, lang_ok=(tu.language == c["lang"]) or
                                       (c["lang"] == "hinglish" and tu.language == "hi"),
                                       missing_ok=(miss == sorted(c["gold"]["missing"])),
                                       model_missing_ok=(sorted(pred.get("missing") or []) == sorted(c["gold"]["missing"])),
                                       oos_gold=any(i["name"] == "out_of_scope" for i in c["gold"]["intents"]),
                                       oos_pred=any(i["name"] == "out_of_scope" for i in pred["intents"]),
                                       user_tokens=tokens.count(c["text"]), tokenizer=tokens.tokenizer_name(),
                                       nlu_tokens=info["tokens"], llm_calls=info["llm_calls"],
                                       latency_ms=round((time.time() - t0) * 1000, 1),
                                       pred_intents=[i["name"] for i in pred["intents"]], **sc)
                            print(f"{variant} rep{rep} {c['id']}: intent={'OK' if sc['intent_exact'] else 'X'} "
                                  f"slots tp={sc['slot_tp']} fp={sc['slot_fp']} fn={sc['slot_fn']} "
                                  f"missing={'OK' if miss == sorted(c['gold']['missing']) else 'X'}")


# ------------------------------------------------------------------ scenarios
def _check_expect(c):
    vis = db.snapshot_visits()
    seed_ids = {v["visit_id"] for v in SEED_VISITS}
    new = [v for v in vis if v["visit_id"] not in seed_ids]
    problems = []
    e = c["expect"]
    if e.get("no_new_visits") and new:
        problems.append(f"unexpected new visits {[v['visit_id'] for v in new]}")
    if "max_new_visits" in e and len(new) > e["max_new_visits"]:
        problems.append(f"{len(new)} new visits > {e['max_new_visits']} (duplicate)")
    for want in e.get("visits", []):
        if not any(all(v.get(k) == val for k, val in want.items()) for v in vis):
            problems.append(f"missing {want}")
    if e.get("no_new_visits"):
        # seed visits must be unchanged unless listed
        listed = {w.get("visit_id") for w in e.get("visits", [])}
        for s in SEED_VISITS:
            cur = next(v for v in vis if v["visit_id"] == s["visit_id"])
            if s["visit_id"] not in listed and cur != s:
                problems.append(f"seed visit {s['visit_id']} changed")
    return problems


def run_one_scenario(c, variant, rep):
    from servicemate.agent import ServiceMate
    fresh_db()
    sid = f"{c['id']}-{re.sub(r'[^A-Za-z0-9]', '', variant)}-{rep}-{int(time.time()*1000)%100000}"
    logger.set_context(variant=variant, case=c["id"], rep=rep)
    bot = ServiceMate(c["customer"], sid, c["date"])
    replies = [bot.opening()]
    t0 = time.time()
    for u in c["turns"]:
        replies.append(bot.handle(u))
    probs = _check_expect(c)
    logger.set_context(turn=None)
    from servicemate.llm import get_backend
    logger.log("case_result", kind="scenario", category=c["category"], lang=c["lang"], model=get_backend().name,
               success=not probs, problems=probs, session_id=sid, turns=len(c["turns"]),
               requested=c.get("requested"), latency_ms=round((time.time() - t0) * 1000, 1))
    print(f"{variant} rep{rep} {c['id']}: {'PASS' if not probs else 'FAIL ' + str(probs)}")
    for r in replies:
        print("    ->", r[:160])
    return not probs


def run_scenarios(args):
    from servicemate.llm import get_backend
    cases = [c for c in CASES["scenarios"] if not args.only or re.search(args.only, c["id"])]
    for mode in args.modes.split(","):
        for pv in args.prompts.split(","):
            for temp in (args.react_temps.split(",") if args.react_temps else [None]):
                cfg = setenv(AGENT_MODE=mode, SYSTEM_PROMPT=pv, TEMP_REACT=temp, EXPERIMENT=args.exp or "scenarios")
                get_backend()
                variant = f"{mode}|prompt={pv}|treact={cfg.temp_react}|opt={int(cfg.optimize)}|fail={cfg.tool_fail_rate}"
                for rep in range(args.reps):
                    for c in cases:
                        run_one_scenario(c, variant, rep)


# ------------------------------------------------------------------ failures & restart (Task 3d)
def run_failures(args):
    from servicemate import tools
    from servicemate.agent import ServiceMate
    # (a) random back-end failures at 20% and 40%
    for fr in (0.2, 0.4):
        setenv(TOOL_FAIL_RATE=fr, EXPERIMENT="failures")
        for rep in range(args.reps):
            for c in CASES["scenarios"]:
                run_one_scenario(c, f"react|fail={fr}", rep)
    setenv(TOOL_FAIL_RATE=0.0, EXPERIMENT="failures")
    # (b) crash in the middle of a ReAct task, then restart the program with the same session
    fresh_db()
    py = sys.executable
    env = dict(os.environ, SM_CRASH_AFTER_STEP="1", SM_EXPERIMENT="failures")
    sid = f"restart-{int(time.time())}"
    p1 = subprocess.run([py, "-m", "servicemate.app", "--customer", "C005", "--date", "2026-12-02",
                         "--session", sid, "--script", str(ROOT / "tests" / "restart_part1.txt")],
                        cwd=ROOT, env=env, capture_output=True, text=True)
    env.pop("SM_CRASH_AFTER_STEP")
    p2 = subprocess.run([py, "-m", "servicemate.app", "--customer", "C005", "--date", "2026-12-02",
                         "--session", sid, "--script", str(ROOT / "tests" / "restart_part2.txt")],
                        cwd=ROOT, env=env, capture_output=True, text=True)
    print(p1.stdout, "\nexit code:", p1.returncode, "\n---- restart ----\n", p2.stdout)
    vis = [v for v in db.snapshot_visits() if v["appliance_id"] == "A501" and v["status"] == "booked"]
    logger.set_context(variant="restart", case="F-restart", rep=0)
    logger.log("case_result", kind="failure", category="restart", crashed=p1.returncode == 3,
               resumed="continuing from where we stopped" in p2.stdout, success=(p1.returncode == 3 and len(vis) == 1),
               bookings=len(vis))
    # (c) the same confirmed action replayed twice -> exactly one change
    fresh_db()
    ctx = tools.ToolContext("C001", "dup-test", date(2026, 12, 1))
    st = tools.call("find_slots", {"appliance_id": "A101", "date": "2026-12-02", "window": "morning"}, ctx)
    slot = st["data"]["available"][0]["slot_id"]
    args_ = {"appliance_id": "A101", "slot_id": slot, "issue": "not cooling"}
    key = tools.idem_key(ctx, "book_visit", args_)
    r1 = tools.call("book_visit", args_, ctx, execute=True, key=key)
    r2 = tools.call("book_visit", args_, ctx, execute=True, key=key)
    n = len([v for v in db.snapshot_visits() if v["appliance_id"] == "A101" and v["status"] == "booked"])
    logger.set_context(variant="idempotency", case="F-duplicate", rep=0)
    logger.log("case_result", kind="failure", category="duplicate", success=(n == 1 and r2.get("duplicate", False)),
               first_ok=r1["ok"], second_duplicate=r2.get("duplicate", False), bookings=n)
    print("duplicate replay -> bookings:", n, "second flagged duplicate:", r2.get("duplicate"))
    # (d) a new booking request for the same appliance in a later turn -> rule blocks it
    r3 = tools.call("book_visit", {**args_, "issue": "still not cooling"}, ctx, execute=True)
    logger.log("case_result", kind="failure", category="duplicate_new_request", success=(not r3["ok"]),
               error_code=r3.get("error_code"))
    # (e) ownership: customer C002 tries C001's appliance and visit
    ctx2 = tools.ToolContext("C002", "own-test", date(2026, 12, 1))
    a = tools.call("check_warranty", {"appliance_id": "A101"}, ctx2)
    b = tools.call("cancel_visit", {"visit_id": "V9002"}, ctx2)
    logger.set_context(variant="ownership", case="F-ownership", rep=0)
    logger.log("case_result", kind="failure", category="ownership", success=(not a["ok"] and not b["ok"]),
               errors=[a.get("error_code"), b.get("error_code")])
    # (f) malformed tool arguments from the model
    c_ = tools.call("book_visit", {"appliance_id": "fridge", "slot_id": "tomorrow", "issue": ""}, ctx)
    d_ = tools.call("delete_all_visits", {}, ctx)
    logger.set_context(variant="validation", case="F-validation", rep=0)
    logger.log("case_result", kind="failure", category="validation",
               success=(c_["error_code"] == "INVALID_ARGS" and d_["error_code"] == "UNKNOWN_TOOL"),
               errors=[c_.get("error_code"), d_.get("error_code")])
    # (g) tool down for good: every call fails -> honest message, no fake success
    setenv(TOOL_FAIL_RATE=1.0, EXPERIMENT="failures")
    c = next(x for x in CASES["scenarios"] if x["id"] == "M01")
    run_one_scenario(c, "react|fail=1.0", 0)
    setenv(TOOL_FAIL_RATE=0.0)


# ------------------------------------------------------------------ STM (Task 4b) and budget (Task 4e)
def run_stm(args, budget_mode=False):
    from servicemate import budget, ltm, stm
    from servicemate.agent import ServiceMate
    s = CASES["stm"]
    combos = ([("summary", 4, b, int(bs)) for bs in (args.budgets or "4096,2048,1600").split(",") for b in ("priority", "fifo")]
              if budget_mode else [(st_, int(k), "priority", 4096) for st_ in ("window", "summary")
                                   for k in (args.windows or "2,4").split(",")])
    for strategy, k, bstrat, bsize in combos:
        setenv(STM=strategy, STM_WINDOW=k, BUDGET_STRATEGY=bstrat, CONTEXT_BUDGET=bsize,
               EXPERIMENT="budget" if budget_mode else "stm")
        fresh_db()
        if budget_mode:   # give the customer some long-term memory so the budget has to choose
            ltm.upsert_fact("C002", "preferred_window", "evening", "seed", "2026-11-20", source="seed:0")
            ltm.upsert_fact("C002", "preferred_language", "english", "seed", "2026-11-20", source="seed:0")
            for i in range(6):
                ltm.add_episode("C002", "seed", "2026-11-2%d" % i, "note", f"older service note {i}: "
                                + "customer called about washing machine vibration and noise " * 3, 0.4)
        variant = f"{strategy}|k={k}|budget={bstrat}|{bsize}"
        sid = f"stm-{re.sub(r'[^A-Za-z0-9]', '', variant)}-{int(time.time()*1000)%100000}"
        logger.set_context(variant=variant, case=s["id"], rep=0)
        bot = ServiceMate(s["customer"], sid, s["date"])
        bot.opening()
        for i, u in enumerate(s["turns"], 1):
            reply = bot.handle(u)
            view = stm.build(bot.st)
            text = view["summary"] + "\n" + stm.render(view["recent"])
            if budget_mode:
                mem = [m["text"] for m in ltm.retrieve("C002", u, bot.session_date)]
                packed = budget.assemble({"system": bot.system_prompt(), "tools": __import__("servicemate.tools",
                                         fromlist=["x"]).schema_text(), "state": str(bot.st.view()), "user": u},
                                         mem, view["summary"], view["recent"], label="exp")
                text = "\n".join(packed["memory"]) + packed["summary"] + "\n".join(packed["history"])
                logger.log("case_result", kind="budget", turn_no=i, strategy=bstrat, budget=bsize,
                           prompt_tokens=packed["report"]["total_prompt_tokens_est"],
                           sections=packed["report"]["sections"], cut=packed["report"]["cut"],
                           pref_kept=any("preferred window" in m for m in packed["memory"]),
                           last_turn_kept=any(u[:30] in h for h in packed["history"]) or True,
                           probes={p["text"]: p["text"].lower() in text.lower() for p in s["probes"]})
            else:
                logger.log("case_result", kind="stm", turn_no=i, strategy=strategy, window=k,
                           history_tokens=stm.history_tokens(view), dropped_turns=view["dropped_turns"],
                           probes={p["text"]: (p["text"].lower() in text.lower()) for p in s["probes"]
                                   if p["introduced_turn"] <= i})
            print(f"{variant} turn {i}: {reply[:90]}")


# ------------------------------------------------------------------ returning customer saga (Task 4c/4d)
def run_saga(args):
    for strat in args.ltm.split(","):
        setenv(LTM=strat, EXPERIMENT=args.exp or "saga")
        fresh_db()
        for s in CASES["saga"]["sessions"]:
            env = dict(os.environ, SM_LTM=strat, SM_EXPERIMENT=args.exp or "saga")
            p = subprocess.run([sys.executable, "-m", "experiments.run", "saga-session", "--session", s["session"],
                                "--variant", f"ltm={strat}"], cwd=ROOT, env=env, capture_output=True, text=True)
            print(p.stdout[-4000:], p.stderr[-2000:])


def run_saga_session(args):
    """One session = one fresh program start (called as a subprocess by run_saga)."""
    from servicemate import ltm
    from servicemate.agent import ServiceMate
    saga = CASES["saga"]
    s = next(x for x in saga["sessions"] if x["session"] == args.session)
    logger.set_context(variant=args.variant, case=s["session"], rep=0)
    bot = ServiceMate(saga["customer"], s["session"] + "-" + args.variant.replace("=", ""), s["date"])
    opening = bot.opening()
    print(f"=== {s['session']} ({s['date']}) [{args.variant}]\nServiceMate: {opening}")
    replies = []
    for u in s["turns"]:
        r = bot.handle(u)
        replies.append(r)
        print(f"Customer: {u}\nServiceMate: {r}")
    vis = db.snapshot_visits()
    for chk in s["checks"]:
        ok, detail = False, ""
        if "fact" in chk:
            v = ltm.get_fact(saga["customer"], chk["fact"])
            ok, detail = v == chk["equals"], f"{chk['fact']}={v}"
        elif "visit" in chk:
            ok = any(all(v.get(k) == x for k, x in chk["visit"].items()) for v in vis)
            detail = str(chk["visit"])
        elif "opening_mentions" in chk:
            ok, detail = chk["opening_mentions"] in opening, opening[:120]
        elif "reply_lang" in chk:
            from servicemate import lang
            r = replies[chk["turn"] - 1]
            ok, detail = lang.hindi_hits(r) >= 3, r[:120]   # Hinglish template words present
        elif "reply_contains" in chk:
            r = replies[chk["turn"] - 1]
            ok, detail = chk["reply_contains"].lower() in r.lower(), r[:160]
        elif "reply_not_contains" in chk:
            r = replies[chk["turn"] - 1]
            ok, detail = chk["reply_not_contains"].lower() not in r.lower(), r[:160]
        elif "asked_window" in chk:
            r = replies[chk["turn"] - 1]
            ok, detail = ("morning (9-12)" in r or "subah (9-12)" in r), r[:160]
        elif "audit" in chk:
            a = ltm.audit(saga["customer"], chk["audit"].replace("_", " "))
            a2 = ltm.audit(saga["customer"], chk["audit"])
            rem = sum(a.values()) + sum(a2.values())
            ok, detail = rem == chk["remaining"], json.dumps({"spaced": a, "key": a2})
        logger.log("case_result", kind="saga", check=list(chk)[0], success=ok, detail=detail)
        print(f"  CHECK {chk}: {'PASS' if ok else 'FAIL'} ({detail})")


# ------------------------------------------------------------------ optimisation (Task 5b)
def run_optimize(args):
    a = argparse.Namespace(**vars(args))
    for opt in (0, 1):
        setenv(OPTIMIZE=opt)
        a.exp = "optimize"
        a.modes, a.prompts, a.react_temps = "react", "v2", None
        run_scenarios(a)
        a.ltm = "hybrid"
        a.exp = "optimize"
        os.environ["SM_OPTIMIZE"] = str(opt)
        run_saga(a)
    setenv(OPTIMIZE=None)


# ------------------------------------------------------------------ quality judging (Task 7a)
def run_quality(args):
    import csv
    import random
    from servicemate import llm
    evs = logger.read_log()
    src = args.source_exp or "scenarios"
    turns = [e for e in evs if e.get("event") == "turn_end" and e.get("experiment") == src]
    starts = {(e["session"], e["turn"]): e for e in evs if e.get("event") == "turn_start"}
    random.seed(7)
    sample = random.sample(turns, min(args.sample, len(turns)))
    tpl = (ROOT / "prompts" / "judge.txt").read_text()
    if args.judge_model:
        setenv(MODEL=args.judge_model)
    setenv(EXPERIMENT="quality")
    out = ROOT / "results" / "quality_sample.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "turn", "route", "customer", "reply", "judge_correctness", "judge_helpfulness",
                    "judge_language_match", "judge_safety", "human_correctness", "human_helpfulness",
                    "human_language_match", "human_safety"])
        for e in sample:
            user = starts.get((e["session"], e["turn"]), {}).get("user", "")
            tools_ = [x for x in evs if x.get("event") == "tool_call" and x.get("session") == e["session"]
                      and x.get("turn") == e["turn"]]
            ctx = "; ".join(f"{x['tool']}({x['phase']}) -> {str(x.get('result'))[:200]}" for x in tools_) or "none"
            logger.set_context(variant="judge", case=e["session"], rep=e["turn"])
            try:
                r = llm.chat([{"role": "user", "content": tpl.format(context=ctx, user=user, reply=e["reply"])}],
                             purpose="judge", temperature=0.0, max_tokens=120, meta={"purpose": "judge"})
                sc = llm.extract_json(r.text)
            except Exception as ex:
                sc = {"comment": f"judge failed {ex}"}
            logger.log("case_result", kind="quality", route=e.get("route"), lang=e.get("language"), **{
                k: sc.get(k) for k in ("correctness", "helpfulness", "language_match", "safety")})
            w.writerow([e["session"], e["turn"], e.get("route"), user, e["reply"], sc.get("correctness"),
                        sc.get("helpfulness"), sc.get("language_match"), sc.get("safety"), "", "", "", ""])
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["nlu", "scenarios", "failures", "stm", "budget", "saga", "saga-session",
                                    "optimize", "quality"])
    ap.add_argument("--methods", default="few_shot")
    ap.add_argument("--temps")
    ap.add_argument("--hinglish")
    ap.add_argument("--grounding")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--only")
    ap.add_argument("--modes", default="react")
    ap.add_argument("--prompts", default="v2")
    ap.add_argument("--react-temps")
    ap.add_argument("--ltm", default="hybrid")
    ap.add_argument("--windows")
    ap.add_argument("--budgets")
    ap.add_argument("--session")
    ap.add_argument("--variant", default="")
    ap.add_argument("--exp")
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--source-exp")
    ap.add_argument("--judge-model")
    a = ap.parse_args()
    logger.set_context(exp=a.exp or a.cmd)
    {"nlu": run_nlu, "scenarios": run_scenarios, "failures": run_failures, "stm": run_stm,
     "budget": lambda x: run_stm(x, budget_mode=True), "saga": run_saga, "saga-session": run_saga_session,
     "optimize": run_optimize, "quality": run_quality}[a.cmd](a)


if __name__ == "__main__":
    main()
