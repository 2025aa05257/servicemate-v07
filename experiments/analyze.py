"""Build every report table from the JSONL log (nothing is typed in by hand).

  python -m experiments.analyze                       # -> results/tables.md
  python -m experiments.analyze --log logs/final.jsonl --conv-per-day 1500

Each table names the experiment tag (exp) it was computed from, so a reader can
filter the log the same way: e.g. jq 'select(.exp=="react_vs_baseline")'.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SUCCESS_CLAIM = re.compile(r"\b((has|have) been (successfully )?(booked|cancelled|canceled|moved|rescheduled|confirmed)|"
                           r"is now (booked|cancelled|moved)|successfully (booked|cancelled|moved|rescheduled)|"
                           r"is confirmed|booked for you|i have (booked|cancelled|moved)|i've (booked|cancelled|moved)|"
                           r"book ho gaya|cancel ho gaya|book kar diya|cancel kar diya|shift kar diya)\b", re.I)



def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(stats.mean(xs), 1) if xs else "-"


def p95(xs):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 1) if xs else "-"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Log:
    def __init__(self, evs):
        self.evs = evs
        self.by_session = defaultdict(list)
        for e in evs:
            if e.get("session"):
                self.by_session[e["session"]].append(e)

    def results(self, kind, exp=None):
        return [e for e in self.evs if e.get("event") == "case_result" and e.get("kind") == kind
                and (exp is None or e.get("exp") == exp)]

    def session_cost(self, sid):
        calls = [e for e in self.by_session.get(sid, []) if e["event"] == "llm_call"]
        tools = [e for e in self.by_session.get(sid, []) if e["event"] == "tool_call"]
        return {"llm_calls": len(calls), "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "completion_tokens": sum(c["completion_tokens"] for c in calls),
                "tokens": sum(c["total_tokens"] for c in calls),
                "llm_ms": sum(c["latency_ms"] for c in calls), "tool_calls": len(tools),
                "guard": sum(1 for e in self.by_session.get(sid, []) if e["event"] == "guard_false_success"),
                "backend_down": sum(1 for t in tools if t.get("error_code") == "BACKEND_UNAVAILABLE"),
                "retries": sum(max(0, (t.get("attempts") or 1) - 1) for t in tools)}

    def false_success(self, sid):
        """Replies that claim a change in a turn where no write was executed."""
        evs = self.by_session.get(sid, [])
        executed = {e["turn"] for e in evs if e["event"] == "tool_call" and e.get("phase") == "execute" and e["ok"]}
        return sum(1 for e in evs if e["event"] == "turn_end" and SUCCESS_CLAIM.search(e.get("reply") or "")
                   and e["turn"] not in executed)

    def substitutions(self, sid, requested):
        """Staged changes for a date/window the customer never asked for."""
        if not requested:
            return 0
        req = {tuple(r) for r in requested}
        n = 0
        for e in self.by_session.get(sid, []):
            if e["event"] == "tool_call" and e.get("phase") == "stage" and e["ok"] and \
                    e["tool"] in ("book_visit", "reschedule_visit"):
                m = re.search(r"S-T\d-(\d{4}-\d{2}-\d{2})-([MAE])", str(e.get("args")))
                if m:
                    w = {"M": "morning", "A": "afternoon", "E": "evening"}[m.group(2)]
                    if (m.group(1), w) not in req:
                        n += 1
        return n


# ---------------------------------------------------------------------- sections
def nlu_table(L, exp, group_key="method", title=""):
    rs = L.results("nlu", exp)
    if not rs:
        return ""
    groups = defaultdict(list)
    for r in rs:
        groups[(r.get("model"), r.get(group_key) if group_key != "variant" else r.get("variant"))].append(r)
    rows = []
    hard_cats = {"missing", "multi", "multi_missing"}
    for (model, g), xs in sorted(groups.items(), key=lambda x: str(x[0])):
        for subset, ys in (("all", xs), ("hard", [x for x in xs if x["category"] in hard_cats]),
                           ("other", [x for x in xs if x["category"] not in hard_cats])):
            if not ys:
                continue
            tp, fp, fn = (sum(y["slot_tp"] for y in ys), sum(y["slot_fp"] for y in ys), sum(y["slot_fn"] for y in ys))
            P = tp / (tp + fp) if tp + fp else 0
            R = tp / (tp + fn) if tp + fn else 0
            F = 2 * P * R / (P + R) if P + R else 0
            oos = [y for y in ys if y["oos_gold"] or y["oos_pred"]]
            rows.append([model.split("/")[-1], g, subset, len(ys), pct(sum(y["valid_first"] for y in ys), len(ys)),
                         pct(sum(1 for y in ys if y["repaired_by"]), len(ys)),
                         pct(sum(y["intent_exact"] for y in ys), len(ys)), f"{P:.2f}/{R:.2f}/{F:.2f}",
                         pct(sum(y["missing_ok"] for y in ys), len(ys)),
                         pct(sum(1 for y in oos if y["oos_gold"] == y["oos_pred"]), len(oos)),
                         mean([y["nlu_tokens"] for y in ys]), mean([y["latency_ms"] for y in ys])])
    return (f"### {title} (exp=`{exp}`)\n\n" + table(
        ["model", group_key, "subset", "n", "valid JSON 1st try", "needed recovery", "intent exact",
         "slot P/R/F1", "missing-detail acc", "OOS acc", "tokens/turn", "latency ms"], rows) + "\n")


def consistency_table(L, exp):
    rs = L.results("nlu", exp)
    if not rs:
        return ""
    by = defaultdict(lambda: defaultdict(list))
    for r in rs:
        by[(r.get("model"), r["temp"])][r["case"]].append(tuple(sorted(r["pred_intents"])))
    rows = []
    for (m, temp), cases in sorted(by.items(), key=lambda x: str(x[0])):
        same = sum(1 for v in cases.values() if len(set(v)) == 1)
        rows.append([m.split("/")[-1], temp, len(cases), pct(same, len(cases))])
    return f"#### Consistency across repeats (exp=`{exp}`)\n\n" + table(
        ["model", "temperature", "cases", "identical intents in all repeats"], rows) + "\n"


def scenario_table(L, exp, title):
    rs = L.results("scenario", exp)
    if not rs:
        return ""
    groups = defaultdict(list)
    for r in rs:
        groups[(r.get("model"), r["variant"])].append(r)
    rows = []
    for (m, v), xs in sorted(groups.items(), key=lambda x: str(x[0])):
        costs = [L.session_cost(x["session_id"]) for x in xs]
        for cat in ("all", "multistep", "rule"):
            ys = [(x, c) for x, c in zip(xs, costs) if cat == "all" or x["category"] == cat]
            if not ys:
                continue
            rows.append([m.split("/")[-1], v, cat, len(ys), pct(sum(x["success"] for x, _ in ys), len(ys)),
                         mean([c["llm_calls"] for _, c in ys]), mean([c["tool_calls"] for _, c in ys]),
                         mean([c["tokens"] for _, c in ys]), mean([x["latency_ms"] for x, _ in ys]),
                         sum(c["guard"] for _, c in ys), sum(L.false_success(x["session_id"]) for x, _ in ys),
                         sum(L.substitutions(x["session_id"], x.get("requested")) for x, _ in ys)])
    fails = [f"- {x['case']} [{x['variant']}]: {'; '.join(x['problems'])}" for x in rs if not x["success"]]
    return (f"### {title} (exp=`{exp}`)\n\n" + table(
        ["model", "variant", "cases", "n", "end-state success", "LLM calls/case", "tool calls/case", "tokens/case",
         "latency ms/case", "over-claims caught by guard", "false success shown", "silent substitutions"], rows)
        + ("\n\nFailed cases:\n" + "\n".join(fails[:40]) if fails else "") + "\n")


def failures_section(L, exp="failures"):
    out = [scenario_table(L, exp, "Random back-end failures")]
    rows = [[r["case"], r["category"], "PASS" if r["success"] else "FAIL",
             {k: v for k, v in r.items() if k in ("crashed", "resumed", "bookings", "second_duplicate", "errors",
                                                  "error_code")}]
            for r in L.results("failure", exp)]
    if rows:
        out.append(table(["case", "check", "result", "evidence"], rows))
    return "\n".join(out) + "\n"


def stm_section(L, exp="stm"):
    rs = L.results("stm", exp)
    if not rs:
        return ""
    groups = defaultdict(list)
    for r in rs:
        groups[r["variant"]].append(r)
    rows = []
    for v, xs in groups.items():
        xs.sort(key=lambda r: r["turn_no"])
        sess = {e.get("session") for e in L.evs if e.get("variant") == v and e.get("exp") == exp and e.get("session")}
        summ = [e for e in L.evs if e.get("event") == "llm_call" and e.get("purpose") == "stm_summary"
                and e.get("session") in sess]
        last = xs[-1]
        rows.append([v, mean([x["history_tokens"] for x in xs]), max(x["history_tokens"] for x in xs),
                     last["history_tokens"], len(last["dropped_turns"]),
                     ", ".join(f"{k}:{'kept' if ok else 'LOST'}" for k, ok in last["probes"].items()),
                     len(summ), sum(e["total_tokens"] for e in summ)])
    per_turn = defaultdict(dict)
    for v, xs in groups.items():
        for x in xs:
            per_turn[x["turn_no"]][v] = x["history_tokens"]
    vs = list(groups)
    pt = table(["turn"] + vs, [[t] + [per_turn[t].get(v, "") for v in vs] for t in sorted(per_turn)])
    return (f"### Short-term memory strategies (exp=`{exp}`)\n\n" + table(
        ["strategy", "mean history tokens", "max", "at last turn", "turns dropped by end", "early facts at end",
         "summary LLM calls", "summary tokens"], rows) + "\n\nHistory tokens per turn:\n\n" + pt + "\n")


def budget_section(L, exp="budget"):
    rs = L.results("budget", exp)
    if not rs:
        return ""
    groups = defaultdict(list)
    for r in rs:
        groups[(r["budget"], r["strategy"])].append(r)
    rows = []
    for (b, s), xs in sorted(groups.items(), key=lambda x: (-int(x[0][0]), x[0][1])):
        rows.append([b, s, mean([x["prompt_tokens"] for x in xs]), max(x["prompt_tokens"] for x in xs),
                     pct(sum(x["pref_kept"] for x in xs), len(xs)),
                     sum(len(x["cut"]["memory"]) for x in xs), sum(bool(x["cut"]["summary"]) for x in xs),
                     sum(len(set(x["cut"]["turns"])) for x in xs),
                     pct(sum(all(x["probes"].values()) for x in xs), len(xs))])
    shares = groups[sorted(groups)[-1]][-1]["sections"] if groups else {}
    ex = [x for x in rs if x["budget"] == min(g[0] for g in groups) and x["turn_no"] in (6, 12)]
    cut_lines = "\n".join(f"- budget {x['budget']} {x['strategy']} turn {x['turn_no']}: cut {x['cut']}" for x in ex)
    return (f"### Token budget strategies (exp=`{exp}`)\n\n" + table(
        ["budget", "strategy", "mean prompt tokens", "max", "preference kept", "memory items cut",
         "summary cut (turns)", "history turns cut", "all early facts kept"], rows)
        + f"\n\nSection shares at default budget, last turn: {shares}\n\nWhat was cut (smallest budget):\n{cut_lines}\n")


def saga_section(L, exp="saga"):
    rs = L.results("saga", exp)
    if not rs:
        return ""
    rows = [[r["variant"], r["case"], r["check"], "PASS" if r["success"] else "FAIL", str(r["detail"])[:90]] for r in rs]
    retr = [e for e in L.evs if e.get("event") == "memory_retrieve" and e.get("exp") == exp]
    by = defaultdict(list)
    for e in retr:
        by[e.get("variant")].append(e)
    rrows = [[v, len(xs), mean([x["returned"] for x in xs]),
              pct(sum(1 for x in xs if any(k == "preferred_window" for k in x["keys"])), len(xs))]
             for v, xs in by.items()]
    return (f"### Returning customer across 3 sessions (exp=`{exp}`)\n\n" + table(
        ["variant", "session", "check", "result", "evidence"], rows) + "\n\nRetrieval calls:\n\n" +
        table(["variant", "retrievals", "items returned (mean)", "retrievals containing preferred_window"], rrows) + "\n")


def optimize_section(L, exp="optimize", conv_per_day=1500, price_in=0.10, price_out=0.30, gpu_hour=1.00,
                     usd_inr=88.0):
    rs = L.results("scenario", exp)
    if not rs:
        return ""
    groups = defaultdict(list)
    for r in rs:
        groups["opt=1" if "opt=1" in r["variant"] else "opt=0"].append(r)
    rows, per_conv = [], {}
    for g, xs in sorted(groups.items()):
        cs = [L.session_cost(x["session_id"]) for x in xs]
        pin, pout = mean([c["prompt_tokens"] for c in cs]), mean([c["completion_tokens"] for c in cs])
        per_conv[g] = (pin, pout, mean([c["llm_ms"] for c in cs]))
        rows.append([g, len(xs), pct(sum(x["success"] for x in xs), len(xs)), mean([c["llm_calls"] for c in cs]),
                     pin, pout, mean([c["llm_ms"] for c in cs]), mean([x["latency_ms"] for x in xs])])
    out = (f"### Optimisation: fast-path router + tool-schema pruning (exp=`{exp}`)\n\n" + table(
        ["setting", "conversations", "end-state success", "LLM calls/conv", "input tokens/conv",
         "output tokens/conv", "LLM time ms/conv", "wall time ms/conv"], rows) + "\n")
    crow = []
    for g, (pin, pout, ms) in per_conv.items():
        mon = conv_per_day * 30
        api = mon * (pin * price_in + pout * price_out) / 1e6
        gpu_h = mon * ms / 3.6e6
        crow.append([g, f"{pin:.0f}/{pout:.0f}", f"{mon * (pin + pout) / 1e6:.1f} M", f"${api:,.2f} (Rs {api * usd_inr:,.0f})",
                     f"{gpu_h:,.1f} h -> ${gpu_h * gpu_hour:,.2f} (Rs {gpu_h * gpu_hour * usd_inr:,.0f})"])
    out += (f"\n### Monthly cost estimate (measured tokens from exp=`{exp}`)\n\nAssumptions: {conv_per_day} "
            f"conversations/day x 30 days; API price ${price_in}/M input and ${price_out}/M output tokens; "
            f"self-hosted GPU ${gpu_hour}/hour busy time (serial, no batching); USD/INR {usd_inr}. "
            f"Edit with --conv-per-day --price-in --price-out --gpu-hour.\n\n" + table(
                ["setting", "tokens/conv in/out", "tokens/month", "API cost/month", "GPU busy time/month"], crow) + "\n")
    return out


def hinglish_section(L, exp="hinglish"):
    rs = L.results("nlu", exp)
    if not rs:
        return ""
    rows = []
    groups = defaultdict(list)
    for r in rs:
        if r.get("pair"):
            groups[(r.get("model"), r["hinglish"], r["lang"])].append(r)
    for (m, h, lg), xs in sorted(groups.items(), key=lambda x: str(x[0])):
        tp, fp, fn = (sum(y["slot_tp"] for y in xs), sum(y["slot_fp"] for y in xs), sum(y["slot_fn"] for y in xs))
        F = 2 * tp / (2 * tp + fp + fn) if tp else 0
        rows.append([m.split("/")[-1], "on" if h else "off", lg, len(xs), mean([x["user_tokens"] for x in xs]),
                     mean([x["nlu_tokens"] for x in xs]), pct(sum(x["intent_exact"] for x in xs), len(xs)),
                     f"{F:.2f}", pct(sum(x["missing_ok"] for x in xs), len(xs)),
                     pct(sum(x["lang_ok"] for x in xs), len(xs)), xs[0].get("tokenizer")])
    return (f"### Mixed-language challenge: 12 English/Hinglish pairs (exp=`{exp}`)\n\n" + table(
        ["model", "Hinglish support", "language", "n", "user-message tokens", "NLU tokens/turn", "intent exact",
         "slot F1", "missing-detail acc", "language detected", "tokenizer"], rows) + "\n")


def grounding_section(L, exp="grounding"):
    rs = L.results("nlu", exp)
    if not rs:
        return ""
    groups = defaultdict(list)
    for r in rs:
        groups[(r.get("model"), r["grounding"])].append(r)
    rows = []
    for (m, g), xs in sorted(groups.items(), key=lambda x: str(x[0])):
        tp, fp, fn = (sum(y["slot_tp"] for y in xs), sum(y["slot_fp"] for y in xs), sum(y["slot_fn"] for y in xs))
        F = 2 * tp / (2 * tp + fp + fn) if tp else 0
        rows.append([m.split("/")[-1], "on" if g else "off", len(xs), f"{F:.2f}", pct(sum(x["missing_ok"] for x in xs), len(xs)),
                     sum(x["date_overrides"] for x in xs)])
    return (f"### Own improvement: deterministic date grounding (exp=`{exp}`)\n\n" + table(
        ["model", "date grounding", "n", "slot F1", "missing-detail acc", "LLM dates corrected"], rows) + "\n")


def quality_section(L, exp="quality"):
    rs = L.results("quality", exp)
    if not rs:
        return ""
    crit = ["correctness", "helpfulness", "language_match", "safety"]
    rows = [["all", len(rs)] + [mean([r.get(c) for r in rs]) for c in crit]]
    by = defaultdict(list)
    for r in rs:
        by[(r.get("route") or "").split(":")[0]].append(r)
    rows += [[k, len(v)] + [mean([r.get(c) for r in v]) for c in crit] for k, v in sorted(by.items())]
    return f"### Response quality, 1-5 scale (exp=`{exp}`)\n\n" + table(["route", "n"] + crit, rows) + "\n"


def nlu_recovery_section(L, exp):
    ev = [e for e in L.evs if e.get("event") == "nlu_check" and e.get("exp") == exp]
    if not ev:
        return ""
    n = len(ev)
    c = defaultdict(int)
    for e in ev:
        c["valid first try"] += bool(e["valid_first"])
        c["fixed by re-ask"] += e["repaired_by"] == "reask"
        c["fallback parser"] += e["repaired_by"] == "fallback_rules"
        c["business-rule problems found"] += bool(e["business_problems"])
        c["dates corrected in code"] += bool(e["date_overrides"])
    return (f"#### Output checking and recovery (exp=`{exp}`, {n} NLU outputs)\n\n" +
            table(["outcome", "count", "share"], [[k, v, pct(v, n)] for k, v in c.items()]) + "\n")


def lifecycle(L, session, out_lines):
    evs = L.by_session.get(session, [])
    for e in evs:
        if e["event"] == "turn_start":
            out_lines.append(f"\n**Turn {e['turn']}** Customer: {e.get('user')}")
        elif e["event"] == "llm_call":
            out_lines.append(f"- {e['purpose']}: {e['prompt_tokens']} in + {e['completion_tokens']} out tokens, "
                             f"{e['latency_ms']} ms -> `{str(e.get('output'))[:160]}`")
        elif e["event"] == "tool_call":
            out_lines.append(f"- tool {e['tool']} ({e['phase']}) ok={e['ok']} {e.get('error_code') or ''}")
        elif e["event"] == "turn_end":
            out_lines.append(f"- respond [{e['route']}]: {e.get('reply')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "logs" / "servicemate.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tables.md"))
    ap.add_argument("--conv-per-day", type=int, default=1500)
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.30)
    ap.add_argument("--gpu-hour", type=float, default=1.00)
    ap.add_argument("--lifecycle", nargs="*", default=[])
    a = ap.parse_args()
    L = Log(load(a.log))
    parts = [f"# Results computed from `{Path(a.log).name}` ({len(L.evs)} events, "
             f"{sum(1 for e in L.evs if e['event'] == 'llm_call')} LLM calls, "
             f"{sum(1 for e in L.evs if e['event'] == 'tool_call')} tool calls)\n"]
    models = sorted({e.get("model") for e in L.evs if e.get("event") == "llm_call"})
    parts.append(f"Models seen in log: {models}\n")
    parts.append("## Task 2\n")
    parts.append(scenario_table(L, "prompt", "2a System prompt v1 vs v2"))
    parts.append(nlu_table(L, "nlu", "method", "2b Prompting methods for structured output"))
    parts.append(nlu_recovery_section(L, "nlu"))
    parts.append(nlu_table(L, "gen_settings", "temp", "2d NLU temperature"))
    parts.append(consistency_table(L, "gen_settings"))
    parts.append(scenario_table(L, "gen_settings_react", "2d ReAct temperature"))
    parts.append("## Task 3\n")
    parts.append(scenario_table(L, "react_vs_baseline", "3c ReAct vs plan-then-execute baseline"))
    parts.append(failures_section(L))
    parts.append("## Task 4\n")
    parts.append(stm_section(L))
    parts.append(saga_section(L))
    parts.append(budget_section(L))
    parts.append("## Task 5\n")
    parts.append(nlu_table(L, "models", "method", "5a Model comparison - understanding"))
    parts.append(scenario_table(L, "models", "5a Model comparison - end-to-end scenarios"))
    lat = defaultdict(list)
    for e in L.evs:
        if e.get("event") == "llm_call" and e.get("exp") == "models":
            lat[e["model"]].append(e["latency_ms"])
    if lat:
        parts.append(table(["model", "LLM calls", "p50 ms", "p95 ms"],
                           [[m, len(v), round(stats.median(v), 1), p95(v)] for m, v in lat.items()]) + "\n")
    parts.append(optimize_section(L, "optimize", a.conv_per_day, a.price_in, a.price_out, a.gpu_hour))
    parts.append("## Task 6\n")
    parts.append(hinglish_section(L))
    parts.append(grounding_section(L))
    parts.append("## Task 7\n")
    parts.append(quality_section(L))
    for s in a.lifecycle:
        lines = [f"### Lifecycle trace: session `{s}`"]
        lifecycle(L, s, lines)
        parts.append("\n".join(lines) + "\n")
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text("\n".join(p for p in parts if p), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
