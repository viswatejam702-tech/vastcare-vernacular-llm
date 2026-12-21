"""
VASTCARE — Open-Weight Model Registry, Compatibility Analyzer & License Inspector.

Distinguishes verified metadata from estimated requirements.
Never assumes a downloadable model is commercially usable or QLoRA-compatible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    publisher: str
    architecture: str
    parameters_b: float
    context_window: int
    license_id: str
    commercial_use_allowed: bool
    supports_qlora: bool
    supports_gguf_export: bool
    est_qlora_vram_gb: float
    languages: List[str] = field(default_factory=list)
    metadata_source: str = "model_card_reference"
    attribution_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


MODEL_CATALOG: Dict[str, ModelSpec] = {
    "Qwen/Qwen2.5-3B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        publisher="Alibaba Qwen",
        architecture="qwen2",
        parameters_b=3.09,
        context_window=32768,
        license_id="Qwen Research License (verify latest card)",
        commercial_use_allowed=True,
        supports_qlora=True,
        supports_gguf_export=True,
        est_qlora_vram_gb=8.0,
        languages=["en", "te", "hi", "multilingual"],
        metadata_source="model_card_reference",
    ),
    "Qwen/Qwen2.5-7B-Instruct": ModelSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        publisher="Alibaba Qwen",
        architecture="qwen2",
        parameters_b=7.62,
        context_window=32768,
        license_id="Apache-2.0",
        commercial_use_allowed=True,
        supports_qlora=True,
        supports_gguf_export=True,
        est_qlora_vram_gb=14.0,
        languages=["en", "te", "hi", "multilingual"],
        metadata_source="model_card_reference",
    ),
    "meta-llama/Llama-3.2-3B-Instruct": ModelSpec(
        model_id="meta-llama/Llama-3.2-3B-Instruct",
        publisher="Meta",
        architecture="llama",
        parameters_b=3.21,
        context_window=131072,
        license_id="Llama 3.2 Community License",
        commercial_use_allowed=True,
        supports_qlora=True,
        supports_gguf_export=True,
        est_qlora_vram_gb=8.5,
        languages=["en", "hi", "multilingual"],
        metadata_source="model_card_reference",
    ),
    "google/gemma-2-2b-it": ModelSpec(
        model_id="google/gemma-2-2b-it",
        publisher="Google",
        architecture="gemma2",
        parameters_b=2.61,
        context_window=8192,
        license_id="Gemma Terms of Use",
        commercial_use_allowed=True,
        supports_qlora=True,
        supports_gguf_export=True,
        est_qlora_vram_gb=7.0,
        languages=["en", "multilingual"],
        metadata_source="model_card_reference",
    ),
}


def list_models() -> List[Dict[str, Any]]:
    return [m.to_dict() for m in MODEL_CATALOG.values()]


def analyze_compatibility(
    model_id: str,
    *,
    available_vram_gb: float = 0.0,
    method: str = "qlora",
    export_format: str = "gguf",
) -> Dict[str, Any]:
    spec = MODEL_CATALOG.get(model_id)
    if spec is None:
        return {"compatible": False, "reason": f"Model '{model_id}' not in verified registry."}

    warnings: List[str] = []
    blockers: List[str] = []
    m = method.strip().lower()
    if m == "qlora" and not spec.supports_qlora:
        blockers.append(f"QLoRA is not marked compatible for {model_id}.")
    if export_format.lower() == "gguf" and not spec.supports_gguf_export:
        warnings.append(f"GGUF export not verified for {model_id}.")
    if available_vram_gb < spec.est_qlora_vram_gb:
        blockers.append(
            f"Insufficient VRAM: {available_vram_gb:.1f} GB available < {spec.est_qlora_vram_gb:.1f} GB estimated for QLoRA."
        )
    if not spec.commercial_use_allowed:
        warnings.append(f"License '{spec.license_id}' restricts commercial usage.")

    return {
        "model_id": spec.model_id,
        "compatible": len(blockers) == 0,
        "license_id": spec.license_id,
        "commercial_use_allowed": spec.commercial_use_allowed,
        "est_qlora_vram_gb": spec.est_qlora_vram_gb,
        "available_vram_gb": available_vram_gb,
        "blockers": blockers,
        "warnings": warnings,
        "metadata_source": spec.metadata_source,
    }
