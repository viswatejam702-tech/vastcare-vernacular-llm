"""
VastCare Dataset Registry, Licence Gate, Temperature Balancer & Contamination Checker
=====================================================================================
Real executable services enforcing:
- Licence verification (blocks QUARANTINED and CC-BY-NC-4.0 for commercial training)
- Evaluation-only protection (IN22-Gen, IN22-Conv, FLORES-200, Belebele, FLEURS)
- Temperature-based multilingual sampling: P(lang) ~ N(lang)^alpha
- Exact normalized SHA-256 benchmark contamination detection
- Token-budget compaction helper to reduce LLM token consumption
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "configs" / "datasets" / "registry.yaml"


def load_registry(path: Path = REGISTRY_PATH) -> List[Dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(data.get("datasets") or [])


def get_dataset(dataset_id: str) -> Optional[Dict[str, Any]]:
    for ds in load_registry():
        if ds.get("id") == dataset_id:
            return ds
    return None


def discover_datasets(
    *,
    task: Optional[str] = None,
    language: Optional[str] = None,
    commercial_only: bool = False,
    exclude_eval_only: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    t_q = (task or "").strip().lower()
    l_q = (language or "").strip().lower()
    for ds in load_registry():
        if t_q and not any(t_q in str(t).lower() for t in (ds.get("tasks") or [])):
            continue
        if l_q and not any(l_q == str(lg).lower() or l_q in str(lg).lower() for lg in (ds.get("languages") or [])):
            continue
        if commercial_only and not ds.get("commercial_use", False):
            continue
        if exclude_eval_only and ds.get("evaluation_only", False):
            continue
        out.append(ds)
    return out


def verify_source_and_licence(dataset_id: str, commercial_use: bool = False) -> Dict[str, Any]:
    ds = get_dataset(dataset_id)
    if not ds:
        return {"dataset_id": dataset_id, "allowed_for_training": False, "reason": "NOT_IN_REGISTRY"}
    status = str(ds.get("status") or "")
    if ds.get("evaluation_only"):
        return {
            "dataset_id": dataset_id,
            "allowed_for_training": False,
            "status": status,
            "reason": "EVALUATION_ONLY_BENCHMARK",
        }
    if "QUARANTINED" in status:
        return {
            "dataset_id": dataset_id,
            "allowed_for_training": False,
            "status": status,
            "reason": f"QUARANTINED: {ds.get('licence')}",
        }
    if commercial_use and not ds.get("commercial_use", False):
        return {
            "dataset_id": dataset_id,
            "allowed_for_training": False,
            "status": status,
            "reason": f"NON_COMMERCIAL_OR_UNVERIFIED_LICENCE: {ds.get('licence')}",
        }
    return {
        "dataset_id": dataset_id,
        "allowed_for_training": True,
        "status": status,
        "licence": ds.get("licence"),
        "reason": "ELIGIBLE_WITH_PROVENANCE",
    }


def compute_temperature_sampling(language_counts: Dict[str, int], alpha: float = 0.5) -> Dict[str, float]:
    """Compute P(lang) proportional to N(lang)^alpha to prevent high-resource dominance."""
    positive = {k: max(0, int(v)) for k, v in language_counts.items() if int(v) > 0}
    if not positive:
        return {}
    a = max(0.0, min(float(alpha), 1.0))
    weights = {k: v ** a for k, v in positive.items()}
    total = sum(weights.values())
    return {k: round(w / total, 4) for k, w in sorted(weights.items())}


def _norm_hash(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def check_benchmark_contamination(train_texts: List[str], eval_texts: List[str]) -> Dict[str, Any]:
    """Detect exact normalized SHA-256 overlap between training and held-out evaluation sets."""
    eval_hashes = {_norm_hash(t): t for t in eval_texts if (t or "").strip()}
    leaked_indices: List[int] = []
    for idx, t in enumerate(train_texts):
        if _norm_hash(t) in eval_hashes:
            leaked_indices.append(idx)
    ratio = round(len(leaked_indices) / max(len(train_texts), 1), 4)
    return {
        "train_count": len(train_texts),
        "eval_count": len(eval_texts),
        "contaminated_count": len(leaked_indices),
        "contamination_ratio": ratio,
        "leaked_indices": leaked_indices[:50],
        "clean": len(leaked_indices) == 0,
    }


def compact_prompt_budget(text: str, max_approx_tokens: int = 400) -> Dict[str, Any]:
    """Trim redundant whitespace and cap context length to cut token cost deterministically."""
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    words = collapsed.split()
    max_words = max(1, int(max_approx_tokens / 1.3))
    kept = words[:max_words]
    compacted = " ".join(kept)
    return {
        "text": compacted,
        "approx_tokens_before": int(len(words) * 1.3),
        "approx_tokens_after": int(len(kept) * 1.3),
        "truncated": len(words) > max_words,
    }
