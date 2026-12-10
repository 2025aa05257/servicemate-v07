"""SQLite database: business data (customers, appliances, technicians, slots,
visits), conversation state and long-term memory. All data is synthetic.

Run `python -m servicemate.db --reset` to rebuild from data/seed_data.json.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

from . import config

SEED_FILE = config.ROOT / "data" / "seed_data.json"

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers(
  customer_id TEXT PRIMARY KEY, name TEXT, phone TEXT, city TEXT, address TEXT);
CREATE TABLE IF NOT EXISTS appliances(
  appliance_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers,
  type TEXT, brand TEXT, model TEXT, purchase_date TEXT, warranty_months INTEGER,
  extended_until TEXT);
CREATE TABLE IF NOT EXISTS technicians(
  tech_id TEXT PRIMARY KEY, name TEXT, skills TEXT, city TEXT);
CREATE TABLE IF NOT EXISTS slots(
  slot_id TEXT PRIMARY KEY, tech_id TEXT REFERENCES technicians, date TEXT,
  window TEXT, capacity INTEGER, booked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS visits(
  visit_id TEXT PRIMARY KEY, customer_id TEXT, appliance_id TEXT, slot_id TEXT,
  date TEXT, window TEXT, issue TEXT, status TEXT, fee INTEGER,
  created_on TEXT, idempotency_key TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS idempotency(
  key TEXT PRIMARY KEY, tool TEXT, result TEXT, created_on TEXT);
CREATE TABLE IF NOT EXISTS conversation_state(
  session_id TEXT PRIMARY KEY, customer_id TEXT, session_date TEXT,
  state_json TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS transcripts(
  session_id TEXT, customer_id TEXT, turn INTEGER, role TEXT, content TEXT);
CREATE TABLE IF NOT EXISTS memory_facts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, member TEXT DEFAULT NULL,
  key TEXT, value TEXT, category TEXT, importance REAL, created_on TEXT,
  updated_on TEXT, source_session TEXT, UNIQUE(customer_id, key));
CREATE TABLE IF NOT EXISTS memory_episodes(
  id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, session_id TEXT,
  date TEXT, kind TEXT, text TEXT, importance REAL);
CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER);
"""

TABLES_WITH_CUSTOMER_TEXT = [
    ("memory_facts", "value"), ("memory_episodes", "text"),
    ("transcripts", "content"), ("conversation_state", "state_json"),
]


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or config.CFG.db_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    return con


@contextmanager
def tx(path: str | None = None):
    con = connect(path)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def next_id(con, name: str, prefix: str, start: int = 1000) -> str:
    row = con.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()
    v = (row["value"] if row else start) + 1
    con.execute("INSERT OR REPLACE INTO counters(name,value) VALUES(?,?)", (name, v))
    return f"{prefix}{v}"


def build_seed() -> dict:
    """Deterministic synthetic data. Written to data/seed_data.json."""
    customers = [
        {"customer_id": "C001", "name": "Ravi Kumar", "phone": "9876500011", "city": "Chennai",
         "address": "12 Lake View Road, Velachery"},
        {"customer_id": "C002", "name": "Priya Sharma", "phone": "9876500022", "city": "Chennai",
         "address": "45 Gandhi Nagar, Adyar"},
        {"customer_id": "C003", "name": "Arjun Mehta", "phone": "9876500033", "city": "Chennai",
         "address": "7 Park Street, T Nagar"},
        {"customer_id": "C004", "name": "Neha Iyer", "phone": "9876500044", "city": "Chennai",
         "address": "88 Temple Lane, Mylapore"},
        {"customer_id": "C005", "name": "Sanjay Verma", "phone": "9876500055", "city": "Chennai",
         "address": "3 Anna Nagar Colony, Anna Nagar"},
    ]
    appliances = [
        # in warranty
        {"appliance_id": "A101", "customer_id": "C001", "type": "ac", "brand": "CoolAir", "model": "CA-15",
         "purchase_date": "2026-03-10", "warranty_months": 12, "extended_until": None},
        # out of warranty
        {"appliance_id": "A102", "customer_id": "C001", "type": "refrigerator", "brand": "FrostKing", "model": "FK-260",
         "purchase_date": "2023-05-02", "warranty_months": 12, "extended_until": None},
        {"appliance_id": "A201", "customer_id": "C002", "type": "washing_machine", "brand": "WashPro", "model": "WP-7",
         "purchase_date": "2025-12-20", "warranty_months": 24, "extended_until": None},
        {"appliance_id": "A202", "customer_id": "C002", "type": "microwave", "brand": "HeatWave", "model": "HW-20",
         "purchase_date": "2022-08-15", "warranty_months": 12, "extended_until": "2027-08-15"},
        {"appliance_id": "A301", "customer_id": "C003", "type": "ac", "brand": "CoolAir", "model": "CA-18",
         "purchase_date": "2024-01-11", "warranty_months": 12, "extended_until": None},
        {"appliance_id": "A302", "customer_id": "C003", "type": "ac", "brand": "CoolAir", "model": "CA-12",
         "purchase_date": "2026-06-01", "warranty_months": 12, "extended_until": None},
        {"appliance_id": "A401", "customer_id": "C004", "type": "water_purifier", "brand": "PureFlow", "model": "PF-5",
         "purchase_date": "2026-09-30", "warranty_months": 12, "extended_until": None},
        {"appliance_id": "A501", "customer_id": "C005", "type": "refrigerator", "brand": "FrostKing", "model": "FK-340",
         "purchase_date": "2026-02-14", "warranty_months": 12, "extended_until": None},
        {"appliance_id": "A502", "customer_id": "C005", "type": "washing_machine", "brand": "WashPro", "model": "WP-8",
         "purchase_date": "2021-07-07", "warranty_months": 12, "extended_until": None},
    ]
    technicians = [
        {"tech_id": "T1", "name": "Tech Anand", "skills": "ac,refrigerator", "city": "Chennai"},
        {"tech_id": "T2", "name": "Tech Bala", "skills": "washing_machine,microwave", "city": "Chennai"},
        {"tech_id": "T3", "name": "Tech Chitra", "skills": "water_purifier,refrigerator,microwave", "city": "Chennai"},
    ]
    slots = []
    d0 = date(2026, 11, 25)
    for i in range(0, 100):
        d = d0 + timedelta(days=i)
        if d.weekday() == 6:  # no visits on Sundays (business rule)
            continue
        for t in technicians:
            for w in ("morning", "afternoon", "evening"):
                slots.append({"slot_id": f"S-{t['tech_id']}-{d.isoformat()}-{w[0].upper()}",
                              "tech_id": t["tech_id"], "date": d.isoformat(), "window": w,
                              "capacity": 2, "booked": 0})
    # fully booked slots to force tool errors / re-planning
    full = {("T1", "2026-12-03", "evening"), ("T1", "2026-12-03", "afternoon"),
            ("T2", "2026-12-04", "morning"), ("T1", "2026-12-15", "morning"),
            ("T1", "2026-12-15", "afternoon"), ("T1", "2026-12-15", "evening")}
    for s in slots:
        if (s["tech_id"], s["date"], s["window"]) in full:
            s["booked"] = s["capacity"]
    visits = [
        {"visit_id": "V9001", "customer_id": "C002", "appliance_id": "A201",
         "slot_id": "S-T2-2026-12-08-M", "date": "2026-12-08", "window": "morning",
         "issue": "drum not spinning", "status": "booked", "fee": 0, "created_on": "2026-11-28",
         "idempotency_key": "seed-1"},
        {"visit_id": "V9002", "customer_id": "C001", "appliance_id": "A102",
         "slot_id": "S-T1-2026-11-27-A", "date": "2026-11-27", "window": "afternoon",
         "issue": "fridge not cooling", "status": "completed", "fee": 499, "created_on": "2026-11-25",
         "idempotency_key": "seed-2"},
        {"visit_id": "V9003", "customer_id": "C004", "appliance_id": "A401",
         "slot_id": "S-T3-2026-12-02-E", "date": "2026-12-02", "window": "evening",
         "issue": "water leaking", "status": "booked", "fee": 0, "created_on": "2026-11-29",
         "idempotency_key": "seed-3"},
    ]
    for v in visits:
        for s in slots:
            if s["slot_id"] == v["slot_id"] and v["status"] == "booked":
                s["booked"] += 1
    return {"customers": customers, "appliances": appliances, "technicians": technicians,
            "slots": slots, "visits": visits}


def reset(path: str | None = None, write_seed_file: bool = True):
    path = path or config.CFG.db_path
    p = Path(path)
    if p.exists():
        p.unlink()
    seed = build_seed()
    if write_seed_file:
        SEED_FILE.parent.mkdir(parents=True, exist_ok=True)
        SEED_FILE.write_text(json.dumps(seed, indent=1))
    with tx(path) as con:
        for table, rows in seed.items():
            for r in rows:
                cols = ",".join(r.keys())
                q = ",".join("?" * len(r))
                con.execute(f"INSERT INTO {table}({cols}) VALUES({q})", tuple(r.values()))
        con.execute("INSERT INTO counters VALUES('visit', 1000)")
    return path


def close_past_visits(today: str, path: str | None = None):
    """Simulates the back office: visits whose date has passed are marked completed."""
    with tx(path) as con:
        con.execute("UPDATE visits SET status='completed' WHERE status='booked' AND date < ?", (today,))


def snapshot_visits(path: str | None = None) -> list[dict]:
    with tx(path) as con:
        return [dict(r) for r in con.execute(
            "SELECT visit_id,customer_id,appliance_id,date,window,status FROM visits ORDER BY visit_id")]


def customer_names(path: str | None = None) -> list[str]:
    with tx(path) as con:
        return [r["name"] for r in con.execute("SELECT name FROM customers")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    if a.reset:
        print("DB rebuilt at", reset())
