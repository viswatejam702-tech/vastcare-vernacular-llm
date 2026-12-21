"""
VASTCARE — GPU Training Preflight & Hard Budget Approval Gate.

Policy:
  - Monthly development budget ceiling: INR 1,000 - 3,000 / month.
  - NEVER launches paid GPU instances autonomously.
  - Requires explicit user approval (`user_approved=True`) and cost estimate.
"""

from __future__ import annotations

from typing import Any, Dict, List

MONTHLY_BUDGET_MIN_INR = 1000.0
MONTHLY_BUDGET_MAX_INR = 3000.0


def evaluate_training_preflight(
    *,
    model_id: str,
    dataset_count: int,
    available_vram_gb: float,
    required_vram_gb: float,
    estimated_hours: float,
    hourly_cost_inr: float,
    provider: str = "manual_runpod",
    user_approved: bool = False,
    consent_verified: bool = False,
) -> Dict[str, Any]:
    estimated_cost_inr = round(max(0.0, estimated_hours) * max(0.0, hourly_cost_inr), 2)
    blockers: List[str] = []
    warnings: List[str] = []

    if dataset_count < 10:
        warnings.append(f"Small dataset ({dataset_count} samples) — suitable for smoke test only, not clinical validation.")
    if dataset_count <= 0:
        blockers.append("Dataset is empty.")
    if available_vram_gb < required_vram_gb:
        blockers.append(
            f"GPU VRAM insufficient ({available_vram_gb:.1f} GB available < {required_vram_gb:.1f} GB required)."
        )
    if not consent_verified:
        blockers.append("Dataset provenance & consent check must pass before training.")
    if estimated_cost_inr > MONTHLY_BUDGET_MAX_INR:
        blockers.append(
            f"Estimated cost INR {estimated_cost_inr:.2f} exceeds monthly ceiling INR {MONTHLY_BUDGET_MAX_INR:.2f}."
        )
    if estimated_cost_inr > 0 and not user_approved:
        blockers.append(
            "Explicit human approval (user_approved=True) is required before paid GPU execution."
        )

    return {
        "model_id": model_id,
        "provider": provider,
        "preflight_passed": len(blockers) == 0,
        "estimated_hours": estimated_hours,
        "estimated_cost_inr": estimated_cost_inr,
        "cost_source": "user_supplied_estimate",
        "budget_cap_inr": MONTHLY_BUDGET_MAX_INR,
        "auto_launch_permitted": False,
        "blockers": blockers,
        "warnings": warnings,
        "shutdown_instruction": "Terminate GPU pod immediately after checkpoint upload to prevent idle billing.",
    }
