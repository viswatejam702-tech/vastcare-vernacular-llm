"""
VASTCARE — Telugu & Multilingual NLP Inspection Lab.

Provides transparent, reproducible script purity, code-mixing, and tokenization
overhead diagnostics for Telugu (U+0C00..U+0C7F), Devanagari/Hindi (U+0900..U+097F),
and Latin/English text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


def analyze_script_and_mixing(text: str) -> Dict[str, Any]:
    s = text or ""
    alpha_chars = [ch for ch in s if ch.isalpha() or ("\u0C00" <= ch <= "\u0C7F") or ("\u0900" <= ch <= "\u097F")]
    total = len(alpha_chars)
    if total == 0:
        return {
            "primary_language": "unknown",
            "telugu_ratio": 0.0,
            "hindi_ratio": 0.0,
            "english_ratio": 0.0,
            "is_code_mixed": False,
            "char_count": 0,
        }

    te = sum(1 for ch in alpha_chars if "\u0C00" <= ch <= "\u0C7F")
    hi = sum(1 for ch in alpha_chars if "\u0900" <= ch <= "\u097F")
    en = sum(1 for ch in alpha_chars if ("a" <= ch.lower() <= "z"))

    te_r = te / total
    hi_r = hi / total
    en_r = en / total

    active_scripts = sum(1 for r in (te_r, hi_r, en_r) if r >= 0.10)
    is_mixed = active_scripts >= 2

    if te_r >= max(hi_r, en_r):
        primary = "te"
    elif hi_r >= max(te_r, en_r):
        primary = "hi"
    else:
        primary = "en"

    return {
        "primary_language": primary,
        "telugu_ratio": round(te_r, 4),
        "hindi_ratio": round(hi_r, 4),
        "english_ratio": round(en_r, 4),
        "is_code_mixed": is_mixed,
        "char_count": total,
    }


def inspect_token_fragmentation(text: str, *, tokens: List[str] | None = None) -> Dict[str, Any]:
    """
    Measures words, characters, and approximate UTF-8 byte/subword fragmentation.
    If an explicit tokenizer output `tokens` is supplied, computes exact tokens/word.
    """
    words = [w for w in re.split(r"\s+", (text or "").strip()) if w]
    word_count = len(words)
    utf8_bytes = len((text or "").encode("utf-8"))
    if tokens is not None:
        tok_count = len(tokens)
        measurement_mode = "exact_tokenizer"
    else:
        # Transparent byte-level approximation when no HF tokenizer is loaded on CPU
        tok_count = max(1, (utf8_bytes + 2) // 3) if utf8_bytes > 0 else 0
        measurement_mode = "utf8_byte_estimate"

    return {
        "word_count": word_count,
        "char_count": len(text or ""),
        "utf8_bytes": utf8_bytes,
        "token_count": tok_count,
        "tokens_per_word": round(tok_count / max(1, word_count), 3),
        "bytes_per_char": round(utf8_bytes / max(1, len(text or "")), 3),
        "measurement_mode": measurement_mode,
    }
