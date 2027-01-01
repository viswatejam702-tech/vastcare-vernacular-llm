"""
VastCare Multilingual Intelligence Engine & Interruption-Safe Language Switcher
==============================================================================
Supports Unicode script detection & NFC normalization across 13 target languages:
Telugu, Hindi, Tamil, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi,
Odia, Assamese, Urdu, and English.

Note: Script detection distinguishes Devanagari (Hindi/Marathi) and Bengali-Assamese
shared scripts honestly and never claims equal base-model fluency across all 13.
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SUPPORTED_LANGUAGES: List[Dict[str, str]] = [
    {"code": "te", "name": "Telugu", "native": "తెలుగు", "script": "Telugu", "model_status": "primary_target"},
    {"code": "hi", "name": "Hindi", "native": "हिन्दी", "script": "Devanagari", "model_status": "supported_adapter"},
    {"code": "ta", "name": "Tamil", "native": "தமிழ்", "script": "Tamil", "model_status": "script_detected_needs_eval"},
    {"code": "kn", "name": "Kannada", "native": "ಕನ್ನಡ", "script": "Kannada", "model_status": "script_detected_needs_eval"},
    {"code": "ml", "name": "Malayalam", "native": "മലയാളം", "script": "Malayalam", "model_status": "script_detected_needs_eval"},
    {"code": "bn", "name": "Bengali", "native": "বাংলা", "script": "Bengali", "model_status": "script_detected_needs_eval"},
    {"code": "mr", "name": "Marathi", "native": "मराठी", "script": "Devanagari", "model_status": "shared_script_hint_needed"},
    {"code": "gu", "name": "Gujarati", "native": "ગુજરાતી", "script": "Gujarati", "model_status": "script_detected_needs_eval"},
    {"code": "pa", "name": "Punjabi", "native": "ਪੰਜਾਬੀ", "script": "Gurmukhi", "model_status": "script_detected_needs_eval"},
    {"code": "or", "name": "Odia", "native": "ଓଡ଼ିଆ", "script": "Odia", "model_status": "script_detected_needs_eval"},
    {"code": "as", "name": "Assamese", "native": "অসমীয়া", "script": "Bengali-Assamese", "model_status": "shared_script_hint_needed"},
    {"code": "ur", "name": "Urdu", "native": "اردو", "script": "Perso-Arabic", "model_status": "script_detected_needs_eval"},
    {"code": "en", "name": "English", "native": "English", "script": "Latin", "model_status": "verified_baseline"},
]

SUPPORTED_CODES = {l["code"] for l in SUPPORTED_LANGUAGES}

_SCRIPT_RANGES: List[Tuple[str, str]] = [
    ("te", r"[\u0C00-\u0C7F]"),
    ("ta", r"[\u0B80-\u0BFF]"),
    ("kn", r"[\u0C80-\u0CFF]"),
    ("ml", r"[\u0D00-\u0D7F]"),
    ("gu", r"[\u0A80-\u0AFF]"),
    ("pa", r"[\u0A00-\u0A7F]"),
    ("or", r"[\u0B00-\u0B7F]"),
    ("ur", r"[\u0600-\u06FF]"),
    ("bn", r"[\u0980-\u09FF]"),
    ("hi", r"[\u0900-\u097F]"),
    ("en", r"[a-zA-Z]"),
]

# Light disambiguation markers for shared scripts
_MARATHI_MARKERS = ("आहे", "नाही", "मला", "तुम्ही", "ळ")
_ASSAMESE_MARKERS = ("ৰ", "ৱ", "আছে", "নহয়")


def normalize_unicode(text: str) -> str:
    """Apply Unicode NFC normalization and collapse excessive whitespace."""
    norm = unicodedata.normalize("NFC", text or "")
    return re.sub(r"[ \t]+", " ", norm).strip()


def detect_language_13(text: str) -> Dict[str, object]:
    """Identify primary language and code-switching mix across the 13 supported languages."""
    norm = normalize_unicode(text)
    counts: Dict[str, int] = {}
    for code, pattern in _SCRIPT_RANGES:
        n = len(re.findall(pattern, norm))
        if n > 0:
            counts[code] = n

    if not counts:
        return {
            "primary_language": "en",
            "is_code_switched": False,
            "detected_scripts": {"en": 0},
            "shared_script_note": "No script characters found; defaulted to English.",
        }

    # Disambiguate shared scripts conservatively
    note = None
    if "hi" in counts and any(m in norm for m in _MARATHI_MARKERS):
        counts["mr"] = counts.pop("hi")
        note = "Devanagari text matched Marathi lexical markers."
    elif "bn" in counts and any(m in norm for m in _ASSAMESE_MARKERS):
        counts["as"] = counts.pop("bn")
        note = "Bengali-Assamese script matched Assamese markers."

    ordered = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    primary = ordered[0][0]
    total_chars = sum(counts.values())
    significant = [code for code, cnt in ordered if cnt / max(total_chars, 1) >= 0.15]
    return {
        "primary_language": primary,
        "is_code_switched": len(significant) > 1,
        "detected_scripts": dict(ordered),
        "shared_script_note": note,
    }


@dataclass
class GenerationState:
    conversation_id: str
    generation_id: str
    output_language: str
    cancelled: bool = False
    started_at: float = field(default_factory=time.perf_counter)
    checkpoint_text: str = ""
    switch_events: List[Dict[str, object]] = field(default_factory=list)


class LiveLanguageStreamController:
    """
    Thread-safe controller preventing stale generation streams from overwriting
    a newer output-language stream after a mid-generation language switch.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: Dict[str, GenerationState] = {}

    def start_generation(self, conversation_id: str, output_language: str) -> GenerationState:
        lang = output_language if output_language in SUPPORTED_CODES else "en"
        with self._lock:
            prev = self._active.get(conversation_id)
            if prev:
                prev.cancelled = True
            state = GenerationState(
                conversation_id=conversation_id,
                generation_id=f"gen_{uuid.uuid4().hex[:10]}",
                output_language=lang,
            )
            self._active[conversation_id] = state
            return state

    def switch_language(
        self,
        conversation_id: str,
        new_language: str,
        checkpoint_text: str = "",
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        lang = new_language if new_language in SUPPORTED_CODES else "en"
        with self._lock:
            prev = self._active.get(conversation_id)
            cancelled_gen_id = None
            prev_lang = None
            if prev:
                prev.cancelled = True
                cancelled_gen_id = prev.generation_id
                prev_lang = prev.output_language
                prev.checkpoint_text = checkpoint_text or prev.checkpoint_text

            new_state = GenerationState(
                conversation_id=conversation_id,
                generation_id=f"gen_{uuid.uuid4().hex[:10]}",
                output_language=lang,
                checkpoint_text=checkpoint_text,
            )
            ack_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            new_state.switch_events.append(
                {
                    "from_language": prev_lang,
                    "to_language": lang,
                    "cancelled_generation_id": cancelled_gen_id,
                    "ack_latency_ms": ack_ms,
                }
            )
            self._active[conversation_id] = new_state
            return {
                "conversation_id": conversation_id,
                "previous_generation_id": cancelled_gen_id,
                "cancelled_previous": cancelled_gen_id is not None,
                "new_generation_id": new_state.generation_id,
                "output_language": lang,
                "checkpoint_preserved_chars": len(checkpoint_text),
                "ui_ack_latency_ms": ack_ms,
            }

    def is_current(self, conversation_id: str, generation_id: str) -> bool:
        with self._lock:
            cur = self._active.get(conversation_id)
            return bool(cur and cur.generation_id == generation_id and not cur.cancelled)


_STREAM_CONTROLLER = LiveLanguageStreamController()


def get_stream_controller() -> LiveLanguageStreamController:
    return _STREAM_CONTROLLER
