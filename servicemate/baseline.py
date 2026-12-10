"""Baseline for Task 3c: single-shot plan-then-execute (no observations).

One LLM call writes the whole tool plan up front; the executor runs it in order.
Values from earlier calls can be referenced as <from:N.first_slot>. There is
no re-planning: if a call fails, execution stops. Cheaper (1 LLM call) but
cannot adapt to tool results (e.g. a full slot).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config, llm, logger, tools

REF = re.compile(r"<from:(\d+)\.first_slot>")


def _resolve(v, results):
    if isinstance(v, str):
        m = REF.fullmatch(v.strip())
        if m:
            n = int(m.group(1)) - 1
            if 0 <= n < len(results):
                r = results[n]
                data = r.get("data") or {}
                avail = data.get("available") if isinstance(data, dict) else None
                alts = r.get("alternatives") or []
                pick = (avail or alts or [{}])[0]
                return pick.get("slot_id", v)
    return v


def run(goal: str, goal_meta: dict, ctx, state, system: str, context: str, tool_names: list[str]) -> dict:
    cfg = config.CFG
    prompt = (Path(cfg.prompts_dir) / "baseline_plan.txt").read_text().format(
        system=system, tools=tools.schema_text(tool_names), goal=goal, context=context)
    stats = {"llm_calls": 0, "tool_calls": 0, "tokens": 0}
    try:
        r = llm.chat([{"role": "system", "content": prompt}, {"role": "user", "content": "Write the plan."}],
                     purpose="baseline_plan", temperature=cfg.temp_react, max_tokens=400,
                     meta={"purpose": "baseline", "goal_meta": goal_meta, "session_date": ctx.session_date.isoformat()})
        stats["llm_calls"] += 1
        stats["tokens"] += r.prompt_tokens + r.completion_tokens
        plan = llm.extract_json(r.text)
        steps = plan.get("plan", [])
        final = plan.get("final_answer")
    except Exception as e:
        logger.log("baseline_end", status="parse_error", detail=str(e)[:200], **stats)
        return {"status": "parse_error", "final": None, "staged": [], "steps": [], **stats}
    results, staged, status = [], [], "final"
    for i, s in enumerate(steps):
        name = s.get("action")
        args = {k: _resolve(v, results) for k, v in (s.get("action_input") or {}).items()}
        res = tools.call(name, args, ctx, execute=False)
        stats["tool_calls"] += 1
        results.append(res)
        if not res["ok"]:
            status = "tool_error"
            break
        if res.get("status") == "needs_confirmation":
            a = tools.TOOLS[name].args.model_validate(args).model_dump()
            staged.append({"tool": name, "args": a, "summary": res["data"]["summary"],
                           "key": tools.idem_key(ctx, name, a)})
    logger.log("baseline_end", status=status, steps=len(results), staged=len(staged), **stats)
    return {"status": status, "final": final, "staged": staged,
            "steps": [{"step": s, "observation": json.dumps(r)[:300]} for s, r in zip(steps, results)], **stats}
