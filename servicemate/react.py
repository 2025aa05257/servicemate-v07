"""Own ReAct loop (Task 3b): Thought -> Action -> Observation -> repeat.

Stopping rules
  * the model returns final_answer;
  * REACT_MAX_STEPS reached (default 6) -> honest fallback answer;
  * the same failing call is requested again -> it is NOT executed; the model
    gets a REPEATED_CALL observation telling it to change plan; a second
    repeat stops the loop;
  * two unparseable steps in a row -> stop (honest fallback);
  * BACKEND_UNAVAILABLE after retries -> stop and tell the customer.
Write tools are only staged here; execution happens after the customer's yes.
The scratchpad is saved to the conversation state after EVERY step so the
loop can resume after a crash/restart (Task 3d).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ValidationError

from . import config, llm, logger, tools


class Step(BaseModel):
    model_config = {"extra": "ignore"}
    thought: str = ""
    action: Optional[str] = None
    action_input: Optional[dict] = None
    final_answer: Optional[str] = None


def _compact(res: dict, limit: int = 700) -> str:
    s = json.dumps(res, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "...}"


def _messages(prompt: str, steps: list[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": prompt},
            {"role": "user", "content": "Begin. Reply with the first step as JSON."}]
    for s in steps:
        msgs.append({"role": "assistant", "content": json.dumps(s["step"], ensure_ascii=False)})
        if "observation" in s:
            msgs.append({"role": "user", "content": "Observation: " + s["observation"]})
    return msgs


def run(goal: str, goal_meta: dict, ctx: tools.ToolContext, state, system: str, context: str,
        tool_names: list[str]) -> dict:
    cfg = config.CFG
    prompt = (Path(cfg.prompts_dir) / "react.txt").read_text().format(
        system=system, tools=tools.schema_text(tool_names), goal=goal, context=context)
    if state.react and state.react.get("goal") == goal and state.react.get("status") == "running":
        steps = state.react["steps"]           # resume after restart
        logger.log("react_resume", from_step=len(steps))
    else:
        steps = []
        state.react = {"goal": goal, "goal_meta": goal_meta, "steps": steps, "status": "running",
                       "context": context, "tool_names": tool_names}
    staged = [s["staged"] for s in steps if s.get("staged")]
    failed_calls: dict[str, int] = {}
    for s in steps:
        if s.get("failed_sig"):
            failed_calls[s["failed_sig"]] = failed_calls.get(s["failed_sig"], 0) + 1
    bad_parses, status, final, repeats = 0, None, None, 0
    stats = {"llm_calls": 0, "tool_calls": 0, "tokens": 0}

    while len(steps) < cfg.react_max_steps:
        msgs = _messages(prompt, steps)
        meta = {"purpose": "react", "goal_meta": goal_meta, "steps": steps,
                "session_date": ctx.session_date.isoformat()}
        try:
            r = llm.chat(msgs, purpose="react", temperature=cfg.temp_react, max_tokens=cfg.max_new_tokens_react,
                         meta=meta, step=len(steps) + 1)
        except RuntimeError:
            status = "llm_error"
            break
        stats["llm_calls"] += 1
        stats["tokens"] += r.prompt_tokens + r.completion_tokens
        try:
            step = Step.model_validate(llm.extract_json(r.text))
            if not step.final_answer and not step.action:
                raise ValueError("neither action nor final_answer")
            bad_parses = 0
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            bad_parses += 1
            logger.log("react_parse_error", step=len(steps) + 1, detail=str(e)[:200], output=r.text)
            if bad_parses >= 2:
                status = "parse_error"
                break
            steps.append({"step": {"thought": "(invalid output)", "action": "none"},
                          "observation": f"FORMAT_ERROR: {str(e)[:150]}. Reply with ONE valid JSON object."})
            continue
        rec = {"step": step.model_dump(exclude_none=True)}
        if step.final_answer:
            final, status = step.final_answer, "final"
            steps.append(rec)
            logger.log("react_step", step=len(steps), kind="final", thought=step.thought)
            break
        sig = f"{step.action}|{json.dumps(step.action_input or {}, sort_keys=True)}"
        if sig in failed_calls:
            repeats += 1
            rec["observation"] = _compact({"ok": False, "error_code": "REPEATED_CALL",
                                           "message": "This exact call already failed. Change your plan: use "
                                                      "the alternatives/errors you got, or finish and explain."})
            steps.append(rec)
            logger.log("react_step", step=len(steps), kind="blocked_repeat", action=step.action)
            if repeats >= 2:
                status = "repeated_failures"
                break
            continue
        res = tools.call(step.action, step.action_input, ctx, execute=False)
        stats["tool_calls"] += 1
        rec["observation"] = _compact(res)
        if not res["ok"]:
            rec["failed_sig"] = sig
            failed_calls[sig] = failed_calls.get(sig, 0) + 1
        elif res.get("status") == "needs_confirmation":
            spec = tools.TOOLS[step.action]
            args = spec.args.model_validate(step.action_input).model_dump()
            item = {"tool": step.action, "args": args, "summary": res["data"]["summary"],
                    "key": tools.idem_key(ctx, step.action, args)}
            if all(x["key"] != item["key"] for x in staged):
                staged.append(item)
                rec["staged"] = item
        steps.append(rec)
        logger.log("react_step", step=len(steps), kind="action", action=step.action, ok=res["ok"],
                   error_code=res.get("error_code"), thought=step.thought)
        state.react["steps"] = steps
        state.save()
        if cfg.crash_after_react_step and len(steps) == cfg.crash_after_react_step:
            logger.log("simulated_crash", step=len(steps))
            os._exit(3)   # simulate the process dying mid-task (Task 3d)
        if res.get("error_code") == "BACKEND_UNAVAILABLE":
            status = "backend_down"
            break
    if status is None:
        status = "max_steps"
    state.react["status"] = "finished"
    state.react["steps"] = steps
    logger.log("react_end", status=status, steps=len(steps), staged=len(staged), **stats)
    return {"status": status, "final": final, "staged": staged, "steps": steps, **stats}
