"""Conversation state kept OUTSIDE the LLM (Task 4a).

The model is stateless; everything it needs is rebuilt each turn from this
object. It is saved to SQLite after every turn *and after every ReAct step*,
so an interrupted task resumes after a restart (Task 3d). 
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from . import db, logger


@dataclass
class ConversationState:
    session_id: str
    customer_id: str
    session_date: str
    turn: int = 0
    language: str = "en"
    # open tasks: [{"intent": "book_visit", "slots": {...}, "status": "collecting|ready|staged|done|failed"}]
    tasks: list = field(default_factory=list)
    # staged write actions awaiting the customer's yes: [{"tool","args","summary","key"}]
    pending_actions: list = field(default_factory=list)
    # preference awaiting consent before saving: {"key","value"}
    pending_memory: dict | None = None
    # in-progress ReAct loop for restart: {"goal","steps":[...],"intents":[...]}
    react: dict | None = None
    # short-term memory
    history: list = field(default_factory=list)       # [{"turn","role","content"}]
    stm_summary: str = ""
    summarised_upto: int = 0
    # things done this session (shown to LTM at session end)
    done: list = field(default_factory=list)

    # ------------------------------------------------------------------
    def save(self):
        with db.tx() as con:
            con.execute("INSERT OR REPLACE INTO conversation_state VALUES(?,?,?,?,?)",
                        (self.session_id, self.customer_id, self.session_date,
                         json.dumps(asdict(self), ensure_ascii=False), time.strftime("%Y-%m-%dT%H:%M:%S")))
        logger.log("state_saved", turn=self.turn, tasks=[(t["intent"], t["status"]) for t in self.tasks],
                   pending_actions=len(self.pending_actions), react_steps=len((self.react or {}).get("steps", [])),
                   history_turns=len(self.history))

    @classmethod
    def load(cls, session_id: str):
        with db.tx() as con:
            row = con.execute("SELECT state_json FROM conversation_state WHERE session_id=?",
                              (session_id,)).fetchone()
        if not row:
            return None
        return cls(**json.loads(row["state_json"]))

    def add_message(self, role: str, content: str):
        self.history.append({"turn": self.turn, "role": role, "content": content})
        with db.tx() as con:
            con.execute("INSERT INTO transcripts VALUES(?,?,?,?,?)",
                        (self.session_id, self.customer_id, self.turn, role, content))

    def open_tasks(self):
        return [t for t in self.tasks if t["status"] not in ("done", "failed", "dropped")]

    def view(self) -> dict:
        """Compact JSON of task state for the prompt."""
        return {"open_tasks": [{"intent": t["intent"], "slots": {k: v for k, v in t["slots"].items() if v},
                                "status": t["status"]} for t in self.open_tasks()],
                "awaiting_confirmation": [p["summary"] for p in self.pending_actions] or None}
