"""Command-line chat UI.

  python -m servicemate.app --customer C001 --date 2026-12-01 --session s1-C001 
  python -m servicemate.app --customer C001 --date 2026-12-01 --session s1-C001 --script tests/demo.txt

Each run is a fresh program start; long-term memory and saved conversation
state are read from the SQLite DB, so a later run with another --date and a
new --session is a returning-customer session, and re-running with the SAME
--session resumes an interrupted task.
"""
from __future__ import annotations

import argparse
import sys

from . import config, logger, tokens


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer", required=True)
    ap.add_argument("--date", required=True, help="session date YYYY-MM-DD")
    ap.add_argument("--session", required=True)
    ap.add_argument("--script", help="file with one customer message per line (non-interactive)")
    ap.add_argument("--show-tokens", action="store_true")
    a = ap.parse_args(argv)
    from .agent import ServiceMate
    from . import llm
    llm.get_backend()
    print(f"[ServiceMate V07 | backend={config.CFG.backend} model={config.CFG.model} "
          f"tokenizer={tokens.tokenizer_name()} | customer={a.customer} date={a.date} session={a.session}]")
    bot = ServiceMate(a.customer, a.session, a.date)
    print("ServiceMate:", bot.opening())
    lines = open(a.script, encoding="utf-8").read().splitlines() if a.script else None
    i = 0
    while True:
        if lines is not None:
            if i >= len(lines):
                break
            msg = lines[i]
            i += 1
            if not msg.strip() or msg.startswith("#"):
                continue
            print("Customer:", msg)
        else:
            try:
                msg = input("Customer: ")
            except EOFError:
                break
        if msg.strip().lower() in ("quit", "exit", "/q"):
            break
        reply = bot.handle(msg)
        print("ServiceMate:", reply)
        if a.show_tokens:
            evs = [e for e in logger.read_log() if e.get("session") == a.session and e.get("turn") == bot.st.turn
                   and e["event"] == "llm_call"]
            print(f"   [turn {bot.st.turn}: {len(evs)} LLM calls, "
                  f"{sum(e['total_tokens'] for e in evs)} tokens]")
    print("[session ended]")


if __name__ == "__main__":
    sys.exit(main())
