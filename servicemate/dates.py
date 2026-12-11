"""Own improvement (Task 6): deterministic date/time grounding.

LLMs are unreliable at turning "kal shaam", "next Friday" or "3rd" into a
calendar date relative to the *session date*. This module resolves such 
expressions in code; the resolved value is used to check / override the LLM's
date slot (see nlu.py). Works for English and Hinglish.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
WEEKDAYS = {
    "monday": 0, "mon": 0, "somvaar": 0, "somwar": 0, "somvar": 0,
    "tuesday": 1, "tue": 1, "mangalvaar": 1, "mangalwar": 1, "mangalvar": 1,
    "wednesday": 2, "wed": 2, "budhvaar": 2, "budhwar": 2, "budhvar": 2,
    "thursday": 3, "thu": 3, "guruvaar": 3, "guruwar": 3, "veervaar": 3,
    "friday": 4, "fri": 4, "shukravaar": 4, "shukrawar": 4, "shukravar": 4,
    "saturday": 5, "sat": 5, "shanivaar": 5, "shaniwar": 5, "shanivar": 5,
    "sunday": 6, "sun": 6, "ravivaar": 6, "raviwar": 6, "itvaar": 6,
}
WINDOW_WORDS = {
    "morning": "morning", "subah": "morning", "savere": "morning", "sawere": "morning",
    "afternoon": "afternoon", "dopahar": "afternoon", "dopehar": "afternoon", "noon": "afternoon",
    "lunch": "afternoon",
    "evening": "evening", "shaam": "evening", "sham": "evening", "night": "evening",
}


def _hour_to_window(h: int) -> str | None:
    if 8 <= h < 12:
        return "morning"
    if 12 <= h < 16:
        return "afternoon"
    if 16 <= h <= 20:
        return "evening"
    return None


def resolve_window(text: str) -> str | None:
    t = text.lower()
    m = re.search(r"\b(\d{1,2})(?::\d{2})?\s*(am|pm|baje)\b", t)
    if m:
        h = int(m.group(1))
        suf = m.group(2)
        if suf == "pm" and h < 12:
            h += 12
        if suf == "baje":  # "4 baje" -> assume daytime hours
            if h < 8:
                h += 12
            if "shaam" in t or "sham" in t:
                h = h + 12 if h < 12 else h
        w = _hour_to_window(h)
        if w:
            return w
    for word, w in WINDOW_WORDS.items():
        if re.search(rf"\b{word}\b", t):
            return w
    return None


def resolve_date(text: str, session: date) -> str | None:
    """Return ISO date for the first date expression found, else None."""
    t = text.lower()
    m = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", t)
    if m:
        return m.group(0)
    if re.search(r"\b(day after tomorrow|parso|parson)\b", t):
        return (session + timedelta(days=2)).isoformat()
    if re.search(r"\b(tomorrow|tmrw|kal)\b", t):   # in a booking desk 'kal' means tomorrow
        return (session + timedelta(days=1)).isoformat()
    if re.search(r"\b(today|aaj|abhi)\b", t):
        return session.isoformat()
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", t)
    if m:
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else session.year
        y = y + 2000 if y < 100 else y
        try:
            cand = date(y, mo, d)
            if not m.group(3) and cand < session:
                cand = date(y + 1, mo, d)
            return cand.isoformat()
        except ValueError:
            return None
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3})[a-z]*\b", t) or \
        re.search(r"\b([a-z]{3})[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m:
        a, b = m.group(1), m.group(2)
        day, mon = (a, b) if a.isdigit() else (b, a)
        if mon in MONTHS and day.isdigit():
            try:
                cand = date(session.year, MONTHS[mon], int(day))
                if cand < session:
                    cand = date(session.year + 1, MONTHS[mon], int(day))
                return cand.isoformat()
            except ValueError:
                return None
    nxt = bool(re.search(r"\b(next|agle|agla|agli)\b", t))
    for word, wd in WEEKDAYS.items():
        if re.search(rf"\b{word}\b", t):
            delta = (wd - session.weekday()) % 7
            if delta == 0:
                delta = 7
            if nxt and delta < 7 and "week" not in t and "hafte" not in t:
                pass  # "next friday" == the coming friday (common Indian-English usage)
            if ("next week" in t or "agle hafte" in t):
                delta = delta if delta >= 7 - session.weekday() else delta + 7
            return (session + timedelta(days=delta)).isoformat()
    m = re.search(r"\b(?:on\s+the\s+|on\s+)?(\d{1,2})(st|nd|rd|th)\b", t)
    if m:
        dd = int(m.group(1))
        y, mo = session.year, session.month
        try:
            cand = date(y, mo, dd)
            if cand <= session:
                mo += 1
                if mo == 13:
                    y, mo = y + 1, 1
                cand = date(y, mo, dd)
            return cand.isoformat()
        except ValueError:
            return None
    return None
