"""Append-only JSONL event log. Every LLM call and tool call is recorded here.

Every number in the report is computed from this file by experiments/analyze_log.py.
Personal details are redacted before writing (Task 4d): names, phone numbers,
e-mails, addresses and raw customer ids never reach the log.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

from . import config

_lock = threading.Lock()
_RUN_ID = None

# Known synthetic PII (names, phones) are loaded from the DB at start-up so the
# redactor can mask them even when they appear inside free text.
_KNOWN_NAMES: set[str] = set()

PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PIN_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")
CUST_RE = re.compile(r"\bC\d{3}\b")
ADDR_RE = re.compile(r"\b\d{1,4}[,\s]+[A-Za-z ]{3,40}(?:road|rd|street|st|nagar|colony|layout|lane)\b", re.I)


def register_names(names):
    for n in names:
        for part in n.split():
            if len(part) > 2:
                _KNOWN_NAMES.add(part)


def customer_hash(customer_id: str | None) -> str | None:
    if not customer_id:
        return None
    return "cust_" + hashlib.sha256(("sm-salt-" + customer_id).encode()).hexdigest()[:10]


def redact(text):
    """Mask personal details in free text before it is logged."""
    if text is None:
        return None
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    t = EMAIL_RE.sub("[EMAIL]", text)
    t = PHONE_RE.sub("[PHONE]", t)
    t = ADDR_RE.sub("[ADDRESS]", t)
    t = PIN_RE.sub("[PIN]", t)
    t = CUST_RE.sub(lambda m: customer_hash(m.group(0)), t)
    for n in _KNOWN_NAMES:
        t = re.sub(rf"\b{re.escape(n)}\b", "[NAME]", t)
    return t


def run_id() -> str:
    global _RUN_ID
    if _RUN_ID is None:
        _RUN_ID = config.CFG.run_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    return _RUN_ID


def set_run_id(rid: str):
    global _RUN_ID
    _RUN_ID = rid


_context: dict = {}


def set_context(**kw):
    """Fields attached to every subsequent event (session, customer, case id...)."""
    for k, v in kw.items():
        if k == "customer_id":
            _context["customer"] = customer_hash(v)
        else:
            _context[k] = v


def clear_context(*keys):
    for k in keys:
        _context.pop(k, None)


def log(event: str, **fields):
    cfg = config.CFG
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S") + f".{int(time.time()*1000)%1000:03d}",
        "run_id": run_id(),
        "experiment": cfg.experiment,
        "event": event,
        **_context,
    }
    for k, v in fields.items():
        if k in ("text", "output", "user", "reply", "prompt_preview", "args", "result", "detail"):
            v = redact(v)
            if isinstance(v, str) and len(v) > 1500:
                v = v[:1500] + "...[truncated]"
        rec[k] = v
    path = Path(cfg.log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False, default=str)
    with _lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return rec


def read_log(path: str | None = None):
    path = path or config.CFG.log_path
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
