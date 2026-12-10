"""Short-term memory strategies (Task 4b).

window  : keep the last k user/assistant pairs verbatim, drop older ones.
summary : keep the last k pairs verbatim + a rolling LLM summary of everything
          older (updated only when turns fall out of the window, so it costs
          one extra LLM call every few turns, not every turn).
"""
from __future__ import annotations

from pathlib import Path

from . import config, llm, tokens


def _pairs_cut(history: list, k: int):
    """Split history into (older, recent) where recent holds the last k turns."""
    turns = sorted({m["turn"] for m in history})
    keep = set(turns[-k:]) if k > 0 else set()
    older = [m for m in history if m["turn"] not in keep]
    recent = [m for m in history if m["turn"] in keep]
    return older, recent


def render(msgs):
    return "\n".join(f"{'Customer' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in msgs)


def build(state, strategy: str | None = None, k: int | None = None) -> dict:
    """Return {"summary": str, "recent": [msgs], "dropped_turns": [..]} for the prompt."""
    strategy = strategy or config.CFG.stm_strategy
    k = config.CFG.stm_window_turns if k is None else k
    older, recent = _pairs_cut(state.history, k)
    dropped = sorted({m["turn"] for m in older})
    if strategy == "window":
        return {"summary": "", "recent": recent, "dropped_turns": dropped}
    # summary buffer: fold newly dropped turns into the rolling summary
    new = [m for m in older if m["turn"] > state.summarised_upto]
    if new:
        tpl = (Path(config.CFG.prompts_dir) / "summary.txt").read_text()
        prompt = tpl.format(previous=state.stm_summary or "none", turns=render(new))
        try:
            r = llm.chat([{"role": "user", "content": prompt}], purpose="stm_summary", temperature=0.0,
                         max_tokens=120, meta={"purpose": "summary", "previous": state.stm_summary,
                                               "turns": new})
            state.stm_summary = r.text.strip()
        except RuntimeError:
            state.stm_summary = (state.stm_summary + " " + render(new))[-600:]
        state.summarised_upto = max(m["turn"] for m in new)
    return {"summary": state.stm_summary, "recent": recent, "dropped_turns": dropped}


def history_tokens(stm: dict) -> int:
    return tokens.count(stm["summary"]) + tokens.count(render(stm["recent"]))
