"""Token counting.

When the HF backend is active we count with the *model's own tokenizer*, so
token numbers (Hinglish vs English cost, budget) are exact for that model.
Otherwise we fall back to an approximate counter (clearly marked in the log).
"""
from __future__ import annotations

import re

_tokenizer = None
_name = "approx"

_APPROX_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def set_tokenizer(tok, name: str):
    global _tokenizer, _name
    _tokenizer = tok
    _name = name


def tokenizer_name() -> str:
    return _name


def count(text: str) -> int:
    if not text:
        return 0
    if _tokenizer is not None:
        return len(_tokenizer.encode(text, add_special_tokens=False))
    # approximation: BPE splits long / rare words into several pieces
    n = 0
    for w in _APPROX_RE.findall(text):
        n += 1 if len(w) <= 4 else 1 + (len(w) - 1) // 4
    return n


def count_messages(messages: list[dict]) -> int:
    # ~4 tokens of chat-template overhead per message
    return sum(count(m["content"]) + 4 for m in messages)


def truncate_to(text: str, max_tokens: int) -> str:
    """Keep the *end* of a text within max_tokens (used for oldest-first cuts)."""
    if count(text) <= max_tokens:
        return text
    words = text.split(" ")
    while words and count(" ".join(words)) > max_tokens:
        words = words[max(1, len(words) // 10):]
    return " ".join(words)
