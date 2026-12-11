"""Special challenge V07 (#2): mixed-language (Hinglish) customers.

Code-level support, not just prompt text:
  1. detect()      - labels each turn en / hinglish / hi (Devanagari) using a
                     romanised-Hindi lexicon + script check; stored in state.
  2. gloss()       - finds Hinglish words that carry slot meaning (kal, shaam,
                     cancel kar do...) and returns English hints that are 
                     injected into the NLU prompt.  
  3. is_yes/is_no  - confirmation words in both languages (haan, ji, theek hai,
                     nahi, mat karo...) so confirmations are never mis-read.
  4. reply language- templates and the response prompt mirror the customer's
                     language (see templates.py).
"""
from __future__ import annotations

import re

# romanised Hindi function / content words common in customer messages
HINDI_WORDS = set("""
hai hain ho tha thi hoga kya kyu kyun kab kaha kahan kaise kaun mera meri mere mujhe muje hum
humein aap aapka aapki aapke tum tumhara ko ka ki ke se mein aur ya bhi nahi nahin mat
haan han haa ji jee theek thik acha accha achha karo karna karni kar kardo kardo kar dena dedo
chahiye chaiye chahte chahta chahti raha rahi rahe rha rhi gaya gayi gaye hua hui huye wala wali wale
kal parso aaj abhi subah dopahar shaam sham raat hafte hafta agle agla agli pichle baje
somvaar mangalvaar budhvaar guruvaar shukravaar shanivaar ravivaar somwar mangalwar budhwar shaniwar
thanda thandi garam chal chalu kharab tuta toota awaz awaaz paani pani aa raha bahut zyada
kam thoda sirf bas phir fir dobara wapas bata batao bataiye dijiye kijiye karwana karwani karwa
mistri bhejo bhejiye bhej aana aayega aayegi wala yaad bhool bhulo bhool jao rakhna rakho mujhko
koi kuch sab sabhi kitna kitni kitne paisa paise charge lagega lagta lagti hogi hoga ghar
""".split())

GLOSS = {
    r"\bkal\b": "kal=tomorrow",
    r"\bparso\b": "parso=day after tomorrow",
    r"\baaj\b": "aaj=today",
    r"\bsubah\b": "subah=morning",
    r"\bdopa?he?har\b": "dopahar=afternoon",
    r"\bsh?aam\b": "shaam=evening",
    r"\bagle hafte\b": "agle hafte=next week",
    r"\b(som|mangal|budh|guru|shukra|shani|ravi)(vaar|war|var)\b": "weekday name in Hindi",
    r"\bcancel kar( ?do|na|en)?\b": "cancel kar do=please cancel (intent cancel_visit)",
    r"\b(book|booking) kar( ?do|na|ni|wa)?\b": "book karna=want to book (intent book_visit)",
    r"\b(mistri|technician) (bhejo|bhejiye|chahiye)\b": "send a technician (intent book_visit)",
    r"\bwarranty (hai|h) kya\b": "is it under warranty? (intent check_warranty)",
    r"\b(nahi|nahin) chal (raha|rahi)\b": "not working (issue)",
    r"\bthanda nahi\b": "not cooling (issue)",
    r"\bpaani (leak|tapak)\b|\bpani (leak|tapak)\b": "water leaking (issue)",
    r"\b(aage|baad me|baad mein) (kar|shift)\b": "move later (intent reschedule_visit)",
    r"\b(reschedule|date badal|date change)\b": "reschedule (intent reschedule_visit)",
    r"\b(kab aayega|kab aayegi|status)\b": "when will technician come (intent visit_status)",
    r"\b(yaad rakh(na|o|iye)?)\b": "remember this (memory save)",
    r"\b(bhool ja(o|iye)?|bhul ja(o|iye)?|mita do|delete kar)\b": "forget this (memory forget)",
    r"\bkapde dhone wali machine\b": "washing machine",
    r"\bfridge\b": "fridge=refrigerator",
    r"\bkitna (charge|paisa)\b|\bcharge lagega\b": "how much fee (policy fees)",
}

YES = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "confirm", "confirmed", "go ahead", "please do",
       "haan", "han", "haa", "ha", "ji", "ji haan", "jee", "theek hai", "thik hai", "kar do", "kardo",
       "haan kar do", "ok kar do", "bilkul", "done", "correct", "sahi hai", "proceed"}
NO = {"no", "n", "nope", "don't", "dont", "cancel that", "stop", "nahi", "nahin", "na", "mat karo",
      "rehne do", "rahne do", "no thanks", "not now", "abhi nahi", "mat"}


def detect(text: str) -> str:
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return "en"
    hits = sum(1 for w in words if w in HINDI_WORDS)
    ratio = hits / len(words)
    return "hinglish" if (hits >= 2 and ratio >= 0.25) or (hits >= 1 and ratio >= 0.5) else "en"


def gloss(text: str) -> list[str]:
    t = text.lower()
    return [hint for pat, hint in GLOSS.items() if re.search(pat, t)]


def _norm(text: str) -> str:
    return re.sub(r"[^\w\s']", " ", text.lower()).strip()


def is_yes(text: str) -> bool:
    t = _norm(text)
    if t in YES:
        return True
    words = t.split()
    return len(words) <= 5 and any(" ".join(words[:k]) in YES for k in (1, 2, 3)) and not is_no(text)


def is_no(text: str) -> bool:
    t = _norm(text)
    if t in NO:
        return True
    words = t.split()
    return len(words) <= 5 and (words[:1] and words[0] in NO or any(w in ("nahi", "nahin", "mat") for w in words))


def hindi_hits(text: str) -> int:
    return sum(1 for w in re.findall(r"[a-zA-Z]+", text.lower()) if w in HINDI_WORDS)
