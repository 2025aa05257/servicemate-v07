"""Long-term memory across sessions (Task 4c) with privacy controls (Task 4d).

What is stored
  facts    : key/value preferences which the customer agreed to save (consent first),
             e.g. preferred_window=evening, preferred_language=hinglish.
             One row per (customer, key): a changed value REPLACES the old one.
  episodes : important past events written by code from successful tool
             results (visit booked / cancelled / moved, repeat complaints).
             These are service records, so no consent prompt, but the
             customer can still ask to forget them.
How it is retrieved
  hybrid (default): score = 0.55*similarity(query, item) + 0.20*recency
                    + 0.15*importance + 0.10*preference_bonus, top-k.
                    Similarity uses char 3-5-gram TF-IDF cosine (works for
                    Hinglish spelling variants and needs no extra model).
  recency (alternative): newest k items, no relevance scoring.
Forget removes the item from facts, episodes, rolling summaries, transcripts
and saved states of that customer, then it audits that nothing is left.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date

from . import config, db, logger

PREF_KEYS = {
    "preferred_window": ["morning", "afternoon", "evening", "subah", "shaam", "dopahar"],
    "preferred_language": ["english", "hinglish", "hindi"],
    "preferred_day": ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "weekend"],
    "contact_note": [],
}


def _today(d):
    return d if isinstance(d, date) else date.fromisoformat(d)


# ------------------------------------------------------------------ write
def upsert_fact(customer_id, key, value, session_id, on, category="preference", importance=0.7, source=None):
    on = _today(on).isoformat()
    with db.tx() as con:
        old = con.execute("SELECT value FROM memory_facts WHERE customer_id=? AND key=?",
                          (customer_id, key)).fetchone()
        con.execute("""INSERT INTO memory_facts(customer_id,key,value,category,importance,created_on,
                       updated_on,source_session) VALUES(?,?,?,?,?,?,?,?)
                       ON CONFLICT(customer_id,key) DO UPDATE SET value=excluded.value,
                       updated_on=excluded.updated_on, source_session=excluded.source_session""",
                    (customer_id, key, value, category, importance, on, on, source or session_id))
    logger.log("memory_write", store="facts", key=key, action="update" if old else "insert",
               replaced=bool(old and old["value"] != value))
    return old["value"] if old else None


def add_episode(customer_id, session_id, on, kind, text, importance=0.6):
    with db.tx() as con:
        con.execute("INSERT INTO memory_episodes(customer_id,session_id,date,kind,text,importance) "
                    "VALUES(?,?,?,?,?,?)", (customer_id, session_id, _today(on).isoformat(), kind, text, importance))
    logger.log("memory_write", store="episodes", kind=kind, action="insert")


# ------------------------------------------------------------------ read
def all_items(customer_id):
    with db.tx() as con:
        facts = [dict(r) for r in con.execute(
            "SELECT * FROM memory_facts WHERE customer_id=? ORDER BY updated_on", (customer_id,))]
        eps = [dict(r) for r in con.execute(
            "SELECT * FROM memory_episodes WHERE customer_id=? ORDER BY date, id", (customer_id,))]
    items = [{"kind": "fact", "id": f["id"], "key": f["key"], "text": f"{f['key'].replace('_', ' ')}: {f['value']}",
              "date": f["updated_on"], "importance": f["importance"], "category": f["category"]} for f in facts]
    items += [{"kind": "episode", "id": e["id"], "key": e["kind"], "text": f"{e['date']}: {e['text']}",
               "date": e["date"], "importance": e["importance"], "category": "episode"} for e in eps]
    return items


def _similarity(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        m = vec.fit_transform([query] + texts)
        return list(cosine_similarity(m[0], m[1:])[0])
    except Exception:  # fallback: word overlap
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", t.lower()))) / (len(q) or 1) for t in texts]


def retrieve(customer_id, query: str, on, k: int | None = None, strategy: str | None = None):
    strategy = strategy or config.CFG.ltm_retrieval
    k = k or config.CFG.ltm_top_k
    items = all_items(customer_id)
    if not items:
        return []
    today = _today(on)
    if strategy == "recency":
        ranked = sorted(items, key=lambda x: x["date"], reverse=True)[:k]
        for r in ranked:
            r["score"] = None
    else:
        sims = _similarity(query, [i["text"] for i in items])
        for it, s in zip(items, sims):
            age = max(0, (today - date.fromisoformat(it["date"])).days)
            rec = math.exp(-age / 30)
            it["score"] = round(0.55 * s + 0.20 * rec + 0.15 * it["importance"]
                                + (0.10 if it["category"] == "preference" else 0), 4)
        ranked = sorted(items, key=lambda x: x["score"], reverse=True)[:k]
    logger.log("memory_retrieve", strategy=strategy, candidates=len(items), returned=len(ranked),
               keys=[r["key"] for r in ranked], scores=[r["score"] for r in ranked])
    return ranked


def get_fact(customer_id, key):
    with db.tx() as con:
        r = con.execute("SELECT value FROM memory_facts WHERE customer_id=? AND key=?", (customer_id, key)).fetchone()
    return r["value"] if r else None


def describe(customer_id) -> dict:
    """Truthful answer to 'What do you remember about me?' straight from the stores."""
    items = all_items(customer_id)
    return {"preferences": [i["text"] for i in items if i["kind"] == "fact"],
            "past_events": [i["text"] for i in items if i["kind"] == "episode"]}


# ------------------------------------------------------------------ forget
def _terms_for(customer_id, key=None, text=None):
    """Work out which stored items the customer means."""
    items = all_items(customer_id)
    if key:
        hit = [i for i in items if i["kind"] == "fact" and i["key"] == key]
        if hit:
            return hit
    if text:
        t = text.lower()
        hit = [i for i in items if any(w in i["text"].lower() for w in re.findall(r"[a-z0-9_]{3,}", t)
                                       if w not in {"forget", "remove", "delete", "about", "please", "that",
                                                    "the", "bhool", "jao", "mera", "meri", "mere", "you",
                                                    "and", "visit", "my"})]
        return hit
    return []


def forget(customer_id, key=None, text=None, everything=False):
    """Remove matching facts/episodes and every copy of their values."""
    targets = all_items(customer_id) if everything else _terms_for(customer_id, key, text)
    removed = {"facts": 0, "episodes": 0, "summaries": 0, "transcripts": 0}
    values, sources = [], []
    with db.tx() as con:
        for t in targets:
            if t["kind"] == "fact":
                row = con.execute("SELECT value, source_session FROM memory_facts WHERE id=?", (t["id"],)).fetchone()
                if row:
                    values.append(row["value"])
                    src = row["source_session"] or ""
                    con.execute("DELETE FROM memory_facts WHERE id=?", (t["id"],))
                    removed["facts"] += 1
                    # transcript turns where the customer stated / confirmed it
                    if ":" in src:
                        sid, turn = src.rsplit(":", 1)
                        sources.append((sid, int(turn)))
                        n = con.execute("UPDATE transcripts SET content='[removed at customer request]' "
                                        "WHERE session_id=? AND customer_id=? AND turn BETWEEN ? AND ?",
                                        (sid, customer_id, int(turn), int(turn) + 1)).rowcount
                        removed["transcripts"] += n
            else:
                con.execute("DELETE FROM memory_episodes WHERE id=?", (t["id"],))
                removed["episodes"] += 1
                values.append(t["text"].split(": ", 1)[-1])
        # scrub rolling summaries / histories in saved states of this customer
        for row in con.execute("SELECT session_id, state_json FROM conversation_state WHERE customer_id=?",
                               (customer_id,)).fetchall():
            st = json.loads(row["state_json"])
            if scrub_state_dict(st, values, sources):
                removed["summaries"] += 1
                con.execute("UPDATE conversation_state SET state_json=? WHERE session_id=?",
                            (json.dumps(st, ensure_ascii=False), row["session_id"]))
    logger.log("memory_forget", targets=[t["key"] for t in targets], removed=removed)
    return targets, removed, values, sources


def scrub_state_dict(st: dict, values: list[str], sources: list[tuple]) -> bool:
    """Remove forgotten values from a state's rolling summary and source turns."""
    changed = False
    for v in values:
        key_words = [w for w in re.findall(r"\w{4,}", v.lower())][:3]
        if st.get("stm_summary") and any(w in st["stm_summary"].lower() for w in key_words):
            sents = re.split(r"(?<=[.!?])\s+", st["stm_summary"])
            st["stm_summary"] = " ".join(s for s in sents if not any(w in s.lower() for w in key_words))
            changed = True
    for sid, turn in sources:
        if st.get("session_id") != sid:
            continue
        for m in st.get("history", []):
            if turn <= m["turn"] <= turn + 1 and m["content"] != "[removed at customer request]":
                m["content"] = "[removed at customer request]"
                changed = True
    return changed


def audit(customer_id, term: str) -> dict:
    """Count remaining occurrences of a term in every memory store (proof of forget)."""
    term_l = f"%{term.lower()}%"
    out = {}
    with db.tx() as con:
        out["memory_facts"] = con.execute("SELECT COUNT(*) c FROM memory_facts WHERE customer_id=? AND "
                                          "(lower(value) LIKE ? OR lower(key) LIKE ?)",
                                          (customer_id, term_l, term_l)).fetchone()["c"]
        out["memory_episodes"] = con.execute("SELECT COUNT(*) c FROM memory_episodes WHERE customer_id=? AND "
                                             "lower(text) LIKE ?", (customer_id, term_l)).fetchone()["c"]
        states = con.execute("SELECT state_json FROM conversation_state WHERE customer_id=?",
                             (customer_id,)).fetchall()
        out["state_summaries"] = sum(1 for s in states
                                     if term.lower() in (json.loads(s["state_json"]).get("stm_summary") or "").lower())
    logger.log("memory_audit", term_len=len(term), remaining=out)
    return out
