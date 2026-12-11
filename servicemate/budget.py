"""Token budget for each prompt (Task 4e).

Budget = CONTEXT_BUDGET (default 4096) of which REPLY_RESERVE (512) is kept
for the model's output. Sections and their priority:

  mandatory : system prompts, tool definitions, task state, current message
  optional  : long-term memory items (ranked), STM summary, recent turns
              (newest first)

priority strategy (default): fill mandatory parts, then add optional parts in
  value order - (1) the newest turn, (2) top-ranked memory items up to a 250-
  token cap, (3) the rolling summary, (4) older turns newest -> oldest, (5) any
  remaining memory - until the budget is full. What did not fit is logged.
fifo strategy (alternative): concatenate memory + summary + history in time
  order and cut tokens from the FRONT until it fits (the classic "truncate the
  oldest context" approach). Cheap, but it drops memory firstly.
"""
from __future__ import annotations

from . import config, logger, tokens


def assemble(mandatory: dict[str, str], memory_items: list[str], summary: str, recent: list[dict],
             strategy: str | None = None, budget: int | None = None, reserve: int | None = None,
             label: str = "") -> dict:
    cfg = config.CFG
    strategy = strategy or cfg.budget_strategy
    budget = budget or cfg.context_budget
    reserve = cfg.reply_reserve if reserve is None else reserve
    avail = budget - reserve
    used = {k: tokens.count(v) for k, v in mandatory.items()}
    left = avail - sum(used.values()) - 20  # 20 tokens of chat-template overhead
    cut = {"memory": [], "summary": False, "turns": []}
    kept_mem, kept_turns, kept_summary = [], [], ""

    def fmt_turn(m):
        return f"{'Customer' if m['role'] == 'user' else 'Assistant'}: {m['content']}"

    if strategy == "fifo":
        blocks = [("memory", i, x) for i, x in enumerate(memory_items)]
        if summary:
            blocks.append(("summary", 0, "Earlier in this conversation: " + summary))
        blocks += [("turn", m["turn"], fmt_turn(m)) for m in recent]
        total = sum(tokens.count(b[2]) for b in blocks)
        while blocks and total > left:
            kind, idx, txt = blocks.pop(0)
            total -= tokens.count(txt)
            if kind == "memory":
                cut["memory"].append(idx)
            elif kind == "summary":
                cut["summary"] = True
            else:
                cut["turns"].append(idx)
        kept_mem = [b[2] for b in blocks if b[0] == "memory"]
        kept_summary = next((b[2] for b in blocks if b[0] == "summary"), "")
        kept_turns_text = [b[2] for b in blocks if b[0] == "turn"]
    else:
        # priority order: (1) the newest turn, (2) top memory items up to MEM_CAP,
        # (3) rolling summary, (4) older turns newest-first, (5) remaining memory.
        MEM_CAP = 250
        turns = sorted({m["turn"] for m in recent}, reverse=True)
        keep_turn_ids = set()

        def turn_cost(tid):
            return sum(tokens.count(fmt_turn(m)) for m in recent if m["turn"] == tid)

        def try_turn(tid):
            nonlocal left
            c = turn_cost(tid)
            if c <= left:
                keep_turn_ids.add(tid)
                left -= c
                return True
            return False

        if turns:
            try_turn(turns[0])
        mem_used, kept_idx = 0, set()
        for i, m in enumerate(memory_items):
            c = tokens.count(m)
            if c <= left and mem_used + c <= MEM_CAP:
                kept_idx.add(i)
                left -= c
                mem_used += c
        if summary:
            s_ = "Earlier in this conversation: " + summary
            c = tokens.count(s_)
            if c <= left:
                kept_summary = s_
                left -= c
            else:
                cut["summary"] = True
        for tid in turns[1:]:
            if not try_turn(tid):
                cut["turns"].append(tid)
        if turns and turns[0] not in keep_turn_ids:
            cut["turns"].insert(0, turns[0])
        for i, m in enumerate(memory_items):
            if i not in kept_idx:
                c = tokens.count(m)
                if c <= left:
                    kept_idx.add(i)
                    left -= c
                else:
                    cut["memory"].append(i)
        kept_mem = [m for i, m in enumerate(memory_items) if i in kept_idx]
        kept_turns_text = [fmt_turn(m) for m in recent if m["turn"] in keep_turn_ids]

    sections = {
        **used,
        "memory": sum(tokens.count(m) for m in kept_mem),
        "summary": tokens.count(kept_summary),
        "history": sum(tokens.count(t) for t in kept_turns_text),
    }
    total = sum(sections.values())
    report = {"strategy": strategy, "budget": budget, "reserve": reserve, "sections": sections,
              "total_prompt_tokens_est": total, "fits": total <= avail, "cut": cut}
    logger.log("budget", label=label, **report)
    return {"memory": kept_mem, "summary": kept_summary, "history": kept_turns_text, "report": report}
