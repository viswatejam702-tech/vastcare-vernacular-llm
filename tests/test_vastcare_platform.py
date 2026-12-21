"""Tests for VASTCARE Model Registry, Budget Preflight, Telugu Lab & SDK."""

from __future__ import annotations

from sdk.vastcare_client import VastCare
from vastcare_lab.budget_preflight import evaluate_training_preflight
from vastcare_lab.model_registry import analyze_compatibility, list_models
from vastcare_lab.telugu_lab import analyze_script_and_mixing, inspect_token_fragmentation


def test_model_registry_and_compatibility():
    models = list_models()
    assert len(models) >= 4
    ok = analyze_compatibility("Qwen/Qwen2.5-3B-Instruct", available_vram_gb=12.0, method="qlora")
    assert ok["compatible"] is True
    low_vram = analyze_compatibility("Qwen/Qwen2.5-7B-Instruct", available_vram_gb=6.0, method="qlora")
    assert low_vram["compatible"] is False
    assert any("VRAM" in b for b in low_vram["blockers"])


def test_budget_preflight_enforces_approval_and_cap():
    unapproved = evaluate_training_preflight(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        dataset_count=100,
        available_vram_gb=16.0,
        required_vram_gb=8.0,
        estimated_hours=2.0,
        hourly_cost_inr=150.0,
        user_approved=False,
        consent_verified=True,
    )
    assert unapproved["preflight_passed"] is False
    assert unapproved["auto_launch_permitted"] is False

    over_cap = evaluate_training_preflight(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        dataset_count=100,
        available_vram_gb=16.0,
        required_vram_gb=8.0,
        estimated_hours=20.0,
        hourly_cost_inr=250.0,
        user_approved=True,
        consent_verified=True,
    )
    assert over_cap["preflight_passed"] is False

    approved = evaluate_training_preflight(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        dataset_count=16,
        available_vram_gb=16.0,
        required_vram_gb=8.0,
        estimated_hours=1.5,
        hourly_cost_inr=120.0,
        user_approved=True,
        consent_verified=True,
    )
    assert approved["preflight_passed"] is True
    assert approved["estimated_cost_inr"] == 180.0


def test_telugu_lab_script_and_fragmentation():
    te = analyze_script_and_mixing("జ్వరం ఉన్నప్పుడు విశ్రాంతి తీసుకోవాలి")
    assert te["primary_language"] == "te"
    assert te["telugu_ratio"] > 0.9
    assert te["is_code_mixed"] is False

    mixed = analyze_script_and_mixing("జ్వరం ఉన్నప్పుడు paracetamol doctor advice")
    assert mixed["is_code_mixed"] is True

    frag = inspect_token_fragmentation("జ్వరం ఉన్నప్పుడు విశ్రాంతి తీసుకోవాలి")
    assert frag["bytes_per_char"] > 2.0
    assert frag["measurement_mode"] == "utf8_byte_estimate"


def test_vastcare_sdk_interface():
    client = VastCare(base_url="https://vastcare-vernacular-llm.onrender.com")
    assert callable(client.health)
    assert callable(client.list_models)
    assert callable(client.chat)
    assert callable(client.health_qa)
