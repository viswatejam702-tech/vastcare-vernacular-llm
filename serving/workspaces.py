"""
VastCare Domain Workspaces, Model Capability Registry & Training Estimator
==========================================================================
Provides honest metadata for the 8 domain workspace templates, base models,
and approximate VRAM/RAM compute estimation (no fabricated training progress).
"""

from __future__ import annotations

from typing import Any, Dict, List

DOMAIN_WORKSPACES: List[Dict[str, Any]] = [
    {
        "id": "healthcare_research",
        "name": "Healthcare Research",
        "domain_notice": "Research & public-health education only — NOT clinical diagnosis or prescribing.",
        "allowed_tools": ["guideline_search", "evidence_verify", "emergency_triage"],
        "default_source_scope": "approved_guidelines",
        "requires_human_review": True,
    },
    {
        "id": "agriculture",
        "name": "Agriculture Intelligence",
        "domain_notice": "Advisory information only — verify pesticide/fertilizer dosage with local extension officers.",
        "allowed_tools": ["document_search", "web_research"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": False,
    },
    {
        "id": "education",
        "name": "Education & Tutoring",
        "domain_notice": "Multilingual learning companion supporting explanations across Indic scripts.",
        "allowed_tools": ["document_search", "web_research"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": False,
    },
    {
        "id": "scientific_research",
        "name": "Scientific Research",
        "domain_notice": "Cite primary papers and surface uncertainty; never invent DOIs or results.",
        "allowed_tools": ["document_search", "web_research", "evidence_verify"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": False,
    },
    {
        "id": "financial_research",
        "name": "Financial Research",
        "domain_notice": "Informational analysis only — NOT licensed financial or investment advice.",
        "allowed_tools": ["document_search", "web_research"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": True,
    },
    {
        "id": "legal_research",
        "name": "Legal Research",
        "domain_notice": "Educational statutory lookup only — NOT legal advice.",
        "allowed_tools": ["document_search", "web_research"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": True,
    },
    {
        "id": "software_engineering",
        "name": "Software Engineering",
        "domain_notice": "Review and test all generated code in an isolated sandbox.",
        "allowed_tools": ["document_search", "web_research"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": False,
    },
    {
        "id": "general_knowledge",
        "name": "General Knowledge Assistant",
        "domain_notice": "General multilingual assistant with explicit source provenance.",
        "allowed_tools": ["document_search", "web_research"],
        "default_source_scope": "local_plus_web",
        "requires_human_review": False,
    },
]

MODEL_CAPABILITY_REGISTRY: List[Dict[str, Any]] = [
    {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "family": "Qwen2.5",
        "params_billions": 3.0,
        "license": "Qwen Research / Apache-2.0 (verify exact card before commercial use)",
        "primary_languages": ["en", "zh", "hi", "te (adapter target)"],
        "supports_qlora_nf4": True,
        "recommended_vram_gb_qlora": 6.0,
        "status": "pinned_base_reference",
    },
    {
        "model_id": "google/gemma-2-2b-it",
        "family": "Gemma 2",
        "params_billions": 2.0,
        "license": "Gemma Terms of Use (gated; review before redistribution)",
        "primary_languages": ["en", "multilingual subset (needs per-lang eval)"],
        "supports_qlora_nf4": True,
        "recommended_vram_gb_qlora": 5.0,
        "status": "candidate_adapter",
    },
    {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "family": "Llama 3.2",
        "params_billions": 3.0,
        "license": "Llama 3.2 Community License (gated)",
        "primary_languages": ["en", "hi", "limited Indic (needs eval)"],
        "supports_qlora_nf4": True,
        "recommended_vram_gb_qlora": 6.0,
        "status": "candidate_adapter",
    },
    {
        "model_id": "sarvamai/sarvam-2b-v0.5",
        "family": "Sarvam",
        "params_billions": 2.0,
        "license": "Check Hugging Face model card before redistribution",
        "primary_languages": ["en", "hi", "te", "ta", "kn", "ml", "bn", "mr", "gu", "pa", "or"],
        "supports_qlora_nf4": True,
        "recommended_vram_gb_qlora": 5.0,
        "status": "indic_candidate_needs_eval",
    },
]


def estimate_training_memory(
    params_billions: float,
    method: str = "qlora_nf4",
    seq_length: int = 1024,
    batch_size: int = 2,
    lora_rank: int = 16,
) -> Dict[str, Any]:
    """Conservative VRAM/RAM estimate for LoRA / QLoRA NF4 / Full Fine-Tuning."""
    p = max(0.1, float(params_billions))
    method_key = (method or "qlora_nf4").lower()
    if method_key == "qlora_nf4":
        weights_gb = p * 0.65
        optimizer_gb = max(0.5, (lora_rank / 16.0) * p * 0.25)
    elif method_key == "lora_fp16":
        weights_gb = p * 2.1
        optimizer_gb = max(0.8, (lora_rank / 16.0) * p * 0.35)
    else:
        weights_gb = p * 2.1
        optimizer_gb = p * 8.0

    activations_gb = (seq_length / 1024.0) * batch_size * p * 0.35
    total_gb = round(weights_gb + optimizer_gb + activations_gb + 1.5, 2)
    fits_free_cpu = total_gb <= 0.5  # Free serverless/Render CPU instances cannot run real LLM fine-tuning
    return {
        "params_billions": p,
        "method": method_key,
        "seq_length": seq_length,
        "batch_size": batch_size,
        "lora_rank": lora_rank,
        "estimated_weights_gb": round(weights_gb, 2),
        "estimated_optimizer_gb": round(optimizer_gb, 2),
        "estimated_activations_gb": round(activations_gb, 2),
        "estimated_total_vram_gb": total_gb,
        "is_estimate": True,
        "can_run_on_free_render_cpu": fits_free_cpu,
        "hardware_guidance": (
            f"Needs ~{total_gb} GB VRAM (e.g. T4/L4/A10G GPU or local GPU workstation). "
            "Do not start LLM fine-tuning jobs on free-tier CPU web hosting."
        ),
    }
