"""
VastCare Hardware-Aware Training Job Manager
============================================
Inspects actual CPU / RAM / CUDA before accepting training jobs.
Never fabricates training progress or starts GPU jobs on free CPU hosting.
"""

from __future__ import annotations

import os
import platform
import sys
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from serving.workspaces import estimate_training_memory

_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def hardware_profile() -> Dict[str, Any]:
    ram_gb: Optional[float] = None
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass

    cuda_avail = False
    cuda_name: Optional[str] = None
    if "torch" in sys.modules:
        t = sys.modules["torch"]
        try:
            cuda_avail = bool(t.cuda.is_available())
            cuda_name = t.cuda.get_device_name(0) if cuda_avail else None
        except Exception:
            pass

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": ram_gb,
        "cuda_available": cuda_avail,
        "gpu_name": cuda_name,
    }


def submit_training_job(
    *,
    model_id: str,
    dataset_id: str,
    params_billions: float = 3.0,
    method: str = "qlora_nf4",
    seq_length: int = 1024,
    batch_size: int = 2,
    lora_rank: int = 16,
) -> Dict[str, Any]:
    hw = hardware_profile()
    est = estimate_training_memory(
        params_billions=params_billions,
        method=method,
        seq_length=seq_length,
        batch_size=batch_size,
        lora_rank=lora_rank,
    )
    can_run = bool(hw["cuda_available"])
    job_id = f"train_{uuid.uuid4().hex[:10]}"
    now = datetime.now(timezone.utc).isoformat()
    job: Dict[str, Any] = {
        "job_id": job_id,
        "model_id": model_id,
        "dataset_id": dataset_id,
        "method": method,
        "status": "queued" if can_run else "blocked_insufficient_hardware",
        "can_run": can_run,
        "hardware": hw,
        "memory_estimate": est,
        "warnings": (
            []
            if can_run
            else [
                "No CUDA GPU detected on this host. Run QLoRA/LoRA training on a GPU workstation or Colab T4/L4 instead of CPU web hosting."
            ]
        ),
        "created_at": now,
        "updated_at": now,
    }
    with _LOCK:
        _JOBS[job_id] = job
    return job


def get_training_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        return _JOBS.get(job_id)


def cancel_training_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        job["status"] = "cancelled"
        job["updated_at"] = datetime.now(timezone.utc).isoformat()
        return job
