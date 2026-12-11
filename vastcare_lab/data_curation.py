"""
Data engineering for VastCare Model Post-Training Lab:
- Schema validation & PII/sensitive-pattern screening
- Exact and near-duplicate deduplication
- Cross-split leakage detection (exact & Jaccard n-gram overlap)
- Stratified train/val/test separation
- Dataset versioning (SHA-256 manifest) & domain/language quality scoring
- Preference-pair construction strictly scoped away from held-out test records
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

TELUGU_CHAR_RE = re.compile(r"[\u0C00-\u0C7F]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AADHAAR_OR_PHONE_RE = re.compile(r"\b(?:\d{12}|(?:\+91[-\s]?)?[6-9]\d{9})\b")
API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{16,})\b")

DATASET_LICENSES: dict[str, dict[str, str]] = {
    "vastcare_clinical_board": {
        "source": "VastCare internal clinician-authored Telugu scenarios (MoHFW/ICMR/NACO/AHA guidelines)",
        "license": "CC-BY-4.0 / Project Internal Research License (non-patient synthetic clinical text)",
        "restrictions": "Educational & research evaluation only; not cleared as an autonomous medical device.",
    },
    "alpaca_translated_filtered": {
        "source": "Cleaned & Telugu-translated general instruction subset derived from Alpaca-style prompts",
        "license": "CC-BY-NC-4.0 (inherited upstream Alpaca research restriction)",
        "restrictions": "Non-commercial research use unless replaced with commercially licensed instruction data.",
    },
}


class CuratedRecord(BaseModel):
    id: str = Field(min_length=1)
    instruction: str = Field(min_length=3)
    input: str = ""
    output: str = Field(min_length=3)
    category: str = "general"
    language: str = "te"
    source: str = "vastcare_clinical_board"
    domain: str = "healthcare_vastcare"
    safety_label: str = "safe"
    license: str | None = None

    def normalized_prompt(self) -> str:
        combined = f"{self.instruction} {self.input}".strip().lower()
        return re.sub(r"\s+", " ", combined)

    def normalized_pair(self) -> str:
        norm_out = re.sub(r"\s+", " ", self.output.strip().lower())
        return f"{self.normalized_prompt()} || {norm_out}"


class CuratedSplitsReport(BaseModel):
    dataset_version_sha256: str
    total_raw_records: int
    valid_records: int
    rejected_invalid: int
    pii_flagged_records: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    train_count: int
    val_count: int
    test_count: int
    cross_split_leakage_exact: int
    cross_split_leakage_near: int
    mean_quality_score: float
    language_distribution: dict[str, int]
    domain_distribution: dict[str, int]
    split_hashes: dict[str, str]


class PreferencePair(BaseModel):
    id: str
    prompt: str
    chosen: str
    rejected: str
    corruption_type: str
    source_split: str


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def jaccard_similarity(a: str, b: str, n: int = 4) -> float:
    sa = _char_ngrams(a, n=n)
    sb = _char_ngrams(b, n=n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def screen_sensitive_patterns(text: str) -> list[str]:
    flags: list[str] = []
    if EMAIL_RE.search(text):
        flags.append("email_pattern")
    if AADHAAR_OR_PHONE_RE.search(text):
        flags.append("phone_or_national_id_pattern")
    if API_KEY_RE.search(text):
        flags.append("api_key_pattern")
    return flags


def score_record_quality(rec: CuratedRecord) -> dict[str, Any]:
    text = f"{rec.instruction} {rec.output}"
    alpha_chars = re.sub(r"[\s\d\W_]+", "", text)
    te_count = len(TELUGU_CHAR_RE.findall(alpha_chars))
    en_count = len(LATIN_CHAR_RE.findall(alpha_chars))
    script_purity = (te_count / len(alpha_chars)) if alpha_chars else 0.0
    out_words = len(rec.output.split())
    in_words = max(1, len(rec.instruction.split()))
    length_ratio = min(1.0, out_words / max(6.0, float(in_words)))
    completeness = 1.0 if len(rec.output.strip()) >= 20 else 0.5
    if rec.language == "te":
        composite = 0.55 * script_purity + 0.25 * length_ratio + 0.20 * completeness
    else:
        non_empty = 1.0 if (te_count + en_count) > 0 else 0.0
        composite = 0.50 * non_empty + 0.30 * length_ratio + 0.20 * completeness
    return {
        "script_purity": round(script_purity, 4),
        "output_word_count": out_words,
        "quality_score": round(max(0.0, min(1.0, composite)), 4),
        "pii_flags": screen_sensitive_patterns(text),
    }


def load_jsonl_records(path: str | Path) -> tuple[list[CuratedRecord], list[dict[str, Any]]]:
    records: list[CuratedRecord] = []
    rejected: list[dict[str, Any]] = []
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Dataset JSONL file not found: {src_path}")
    for line_no, raw_line in enumerate(src_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            payload = json.loads(raw_line)
            if not payload.get("license"):
                payload["license"] = DATASET_LICENSES.get(
                    payload.get("source", ""), {}
                ).get("license", "unspecified_research")
            records.append(CuratedRecord.model_validate(payload))
        except (json.JSONDecodeError, ValidationError) as exc:
            rejected.append({"line": line_no, "error": str(exc)})
    return records, rejected


def deduplicate_records(
    records: list[CuratedRecord],
    *,
    near_dup_threshold: float = 0.88,
) -> tuple[list[CuratedRecord], int, int]:
    seen_exact: set[str] = set()
    kept: list[CuratedRecord] = []
    exact_removed = 0
    near_removed = 0
    for rec in records:
        sig = hashlib.sha256(rec.normalized_pair().encode("utf-8")).hexdigest()
        if sig in seen_exact:
            exact_removed += 1
            continue
        is_near = any(
            jaccard_similarity(rec.normalized_prompt(), prev.normalized_prompt()) >= near_dup_threshold
            for prev in kept
        )
        if is_near:
            near_removed += 1
            continue
        seen_exact.add(sig)
        kept.append(rec)
    return kept, exact_removed, near_removed


def detect_cross_split_leakage(
    splits: dict[str, list[CuratedRecord]],
    *,
    near_threshold: float = 0.82,
) -> dict[str, Any]:
    """
    Detects exact and near-duplicate prompt/response leakage across splits (train vs val/test).
    """
    pairs_to_check = [("train", "val"), ("train", "test"), ("val", "test")]
    exact_leaks: list[dict[str, str]] = []
    near_leaks: list[dict[str, Any]] = []
    for a_name, b_name in pairs_to_check:
        a_recs = splits.get(a_name, [])
        b_recs = splits.get(b_name, [])
        a_map = {r.normalized_prompt(): r.id for r in a_recs}
        for rb in b_recs:
            norm_b = rb.normalized_prompt()
            if norm_b in a_map:
                exact_leaks.append({"split_a": a_name, "id_a": a_map[norm_b], "split_b": b_name, "id_b": rb.id})
                continue
            for ra in a_recs:
                sim = jaccard_similarity(norm_b, ra.normalized_prompt())
                if sim >= near_threshold:
                    near_leaks.append(
                        {
                            "split_a": a_name,
                            "id_a": ra.id,
                            "split_b": b_name,
                            "id_b": rb.id,
                            "jaccard": round(sim, 4),
                        }
                    )
                    break
    return {
        "exact_leak_count": len(exact_leaks),
        "near_leak_count": len(near_leaks),
        "exact_leaks": exact_leaks,
        "near_leaks": near_leaks,
    }


def deterministic_stratified_split(
    records: list[CuratedRecord],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[CuratedRecord]]:
    """
    Reproducibly splits deduplicated records into train/val/test stratified by (domain, language).
    """
    if val_ratio + test_ratio >= 0.8:
        raise ValueError("Combined val_ratio + test_ratio must stay below 0.8.")
    strata: dict[tuple[str, str], list[CuratedRecord]] = defaultdict(list)
    for r in records:
        strata[(r.domain, r.language)].append(r)

    train: list[CuratedRecord] = []
    val: list[CuratedRecord] = []
    test: list[CuratedRecord] = []

    for stratum_key in sorted(strata):
        items = sorted(
            strata[stratum_key],
            key=lambda x: hashlib.sha256(f"{seed}:{x.id}".encode()).hexdigest(),
        )
        n = len(items)
        if n < 3:
            train.extend(items)
            continue
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        if n_test + n_val >= n:
            n_test = 1
            n_val = 1 if n >= 3 else 0
        test.extend(items[:n_test])
        val.extend(items[n_test : n_test + n_val])
        train.extend(items[n_test + n_val :])

    return {"train": train, "val": val, "test": test}


def audit_and_curate_existing_splits(
    train_path: str | Path,
    val_path: str | Path,
    test_path: str | Path,
    *,
    manifest_out: str | Path | None = None,
) -> tuple[dict[str, list[CuratedRecord]], CuratedSplitsReport]:
    """
    Audits existing train/val/test splits for schema validity, PII flags,
    quality scores, duplicates, and cross-split leakage without modifying original files.
    """
    splits: dict[str, list[CuratedRecord]] = {}
    all_rejected = 0
    raw_total = 0
    pii_flagged = 0
    quality_scores: list[float] = []
    lang_counts: Counter[str] = Counter()
    dom_counts: Counter[str] = Counter()
    split_hashes: dict[str, str] = {}

    for name, path in [("train", train_path), ("val", val_path), ("test", test_path)]:
        recs, rej = load_jsonl_records(path)
        all_rejected += len(rej)
        raw_total += len(recs) + len(rej)
        splits[name] = recs
        split_hashes[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
        for rec in recs:
            q = score_record_quality(rec)
            quality_scores.append(float(q["quality_score"]))
            if q["pii_flags"]:
                pii_flagged += 1
            lang_counts[rec.language] += 1
            dom_counts[rec.domain] += 1

    # Audit internal duplicates per split and cross-split leakage
    combined = splits["train"] + splits["val"] + splits["test"]
    _, exact_dups, near_dups = deduplicate_records(combined)
    leakage = detect_cross_split_leakage(splits)

    combined_hash = hashlib.sha256(
        "|".join(f"{k}:{split_hashes[k]}" for k in ("train", "val", "test")).encode("utf-8")
    ).hexdigest()

    report = CuratedSplitsReport(
        dataset_version_sha256=combined_hash,
        total_raw_records=raw_total,
        valid_records=len(combined),
        rejected_invalid=all_rejected,
        pii_flagged_records=pii_flagged,
        exact_duplicates_removed=exact_dups,
        near_duplicates_removed=near_dups,
        train_count=len(splits["train"]),
        val_count=len(splits["val"]),
        test_count=len(splits["test"]),
        cross_split_leakage_exact=leakage["exact_leak_count"],
        cross_split_leakage_near=leakage["near_leak_count"],
        mean_quality_score=round(sum(quality_scores) / max(1, len(quality_scores)), 4),
        language_distribution=dict(lang_counts),
        domain_distribution=dict(dom_counts),
        split_hashes=split_hashes,
    )

    if manifest_out is not None:
        out_path = Path(manifest_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return splits, report


def prepare_preference_pairs(
    train_records: list[CuratedRecord],
    *,
    max_pairs: int = 16,
) -> list[PreferencePair]:
    """
    Constructs preference pairs (chosen vs corrupted/Telugish/truncated rejected) strictly
    from training records so test records are never touched during preference optimization.
    """
    pairs: list[PreferencePair] = []
    for idx, rec in enumerate(train_records[:max_pairs]):
        words = rec.output.split()
        if idx % 2 == 0 and len(words) > 6:
            rejected = " ".join(words[: max(3, len(words) // 4)]) + " Consult doctor."
            ctype = "premature_truncation_and_code_mix"
        else:
            rejected = (
                "General advice: take water and rest; exact local clinical protocol "
                "details are omitted."
            )
            ctype = "non_vernacular_generic_evasion"
        prompt = rec.instruction if not rec.input else f"{rec.instruction}\n{rec.input}"
        pairs.append(
            PreferencePair(
                id=f"pref_{rec.id}",
                prompt=prompt,
                chosen=rec.output,
                rejected=rejected,
                corruption_type=ctype,
                source_split="train",
            )
        )
    return pairs
