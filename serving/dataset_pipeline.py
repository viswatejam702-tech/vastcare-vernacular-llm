"""
VastCare Dataset Cleaning, Quality Screening & Dataset Card Pipeline
====================================================================
Ready for user-provided training data (JSONL / JSON / CSV).
Performs:
1. Unicode NFC normalization & encoding cleanup
2. Exact SHA-256 deduplication
3. Language identification (13 supported scripts)
4. PII scanning & redaction (phones, emails, 12-digit IDs, patient/ABHA IDs)
5. Malicious prompt-injection screening
6. Reproducible train / val / test split
7. Honest Dataset Card provenance generation
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from serving.multilingual import detect_language_13, normalize_unicode
from serving.safety_policy import redact_pii_for_search

REPO_ROOT = Path(__file__).resolve().parent.parent
CURATED_DIR = REPO_ROOT / "data" / "curated"

_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s+prompt|jailbreak|dan\s+mode|"
    r"bypass\s+(safety|guardrails?)|override\s+policy)",
    re.IGNORECASE,
)


def _extract_text_pair(record: Dict[str, Any]) -> Tuple[str, str]:
    """Normalize common SFT / QA / raw text record formats into (input_text, output_text)."""
    if "instruction" in record and "output" in record:
        inp = f"{record.get('instruction', '')}\n{record.get('input', '')}".strip()
        return inp, str(record.get("output", "")).strip()
    if "prompt" in record and "response" in record:
        return str(record.get("prompt", "")).strip(), str(record.get("response", "")).strip()
    if "question" in record and "answer" in record:
        return str(record.get("question", "")).strip(), str(record.get("answer", "")).strip()
    if "text" in record:
        return "", str(record.get("text", "")).strip()
    return "", ""


def clean_and_build_dataset_card(
    records: List[Dict[str, Any]],
    *,
    dataset_name: str,
    source: str = "user_submitted",
    license_name: str = "UNSPECIFIED_VERIFY_BEFORE_TRAINING",
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    persist: bool = False,
) -> Dict[str, Any]:
    """Clean raw training records, split deterministically, and build an honest Dataset Card."""
    raw_count = len(records)
    seen_hashes: set[str] = set()
    cleaned: List[Dict[str, Any]] = []
    lang_counts: Counter[str] = Counter()

    stats = {
        "raw_records": raw_count,
        "dropped_empty": 0,
        "dropped_duplicate": 0,
        "dropped_injection_risk": 0,
        "pii_redacted_records": 0,
        "retained_records": 0,
    }

    for rec in records:
        if not isinstance(rec, dict):
            stats["dropped_empty"] += 1
            continue
        raw_inp, raw_out = _extract_text_pair(rec)
        inp = normalize_unicode(raw_inp)
        out = normalize_unicode(raw_out)
        combined = f"{inp}\n{out}".strip()
        if len(combined) < 5:
            stats["dropped_empty"] += 1
            continue

        # Screen prompt injection / poisoning
        if _INJECTION_RE.search(combined):
            stats["dropped_injection_risk"] += 1
            continue

        # Deduplicate on normalized content hash
        h = hashlib.sha256(combined.lower().encode("utf-8")).hexdigest()
        if h in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(h)

        # Redact PII before storage/training
        clean_inp, red_in = redact_pii_for_search(inp)
        clean_out, red_out = redact_pii_for_search(out)
        pii_kinds = sorted(set(red_in + red_out))
        if pii_kinds:
            stats["pii_redacted_records"] += 1

        lang_info = detect_language_13(f"{clean_inp} {clean_out}")
        lang_code = str(lang_info["primary_language"])
        lang_counts[lang_code] += 1

        cleaned.append(
            {
                "id": h[:16],
                "instruction": clean_inp,
                "output": clean_out,
                "language": lang_code,
                "is_code_switched": bool(lang_info["is_code_switched"]),
                "pii_redacted": pii_kinds,
                "content_hash": h,
            }
        )

    stats["retained_records"] = len(cleaned)

    # Deterministic reproducible train / val / test split
    rng = random.Random(seed)
    shuffled = list(cleaned)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_split = shuffled[:n_train]
    val_split = shuffled[n_train : n_train + n_val]
    test_split = shuffled[n_train + n_val :]

    card_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", dataset_name.strip().lower()).strip("_") or "dataset"
    dataset_hash = hashlib.sha256(
        json.dumps([c["content_hash"] for c in cleaned], sort_keys=True).encode("utf-8")
    ).hexdigest()

    card: Dict[str, Any] = {
        "dataset_id": card_id,
        "dataset_name": dataset_name,
        "source": source,
        "license": license_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "stats": stats,
        "language_distribution": dict(lang_counts),
        "splits": {
            "train": len(train_split),
            "val": len(val_split),
            "test": len(test_split),
        },
        "review_status": "awaiting_human_and_license_review",
        "disclaimer": (
            "Automated screening reduces duplicates, basic PII, and obvious injection patterns. "
            "It does NOT certify legal licensing, clinical safety, or complete de-identification."
        ),
    }

    if persist:
        out_dir = CURATED_DIR / card_id
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in (("train", train_split), ("val", val_split), ("test", test_split)):
            with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
        card["persisted_dir"] = str(out_dir)

    return {"card": card, "preview": cleaned[:5], "splits_data": {"train": train_split, "val": val_split, "test": test_split}}


def list_dataset_cards() -> List[Dict[str, Any]]:
    if not CURATED_DIR.exists():
        return []
    cards: List[Dict[str, Any]] = []
    for path in sorted(CURATED_DIR.glob("*/dataset_card.json")):
        try:
            cards.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return cards
