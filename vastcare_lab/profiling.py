"""
PyTorch profiler bottleneck analysis for VastCare Model Post-Training Lab.
Measures real dataloader vs forward/backward/optimizer CPU time and top operators.
"""

from __future__ import annotations

import time
from typing import Any

import psutil
import torch
from pydantic import BaseModel
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader

from .config import PostTrainingExperimentConfig
from .data_curation import CuratedRecord
from .trainer import SupervisedCausalDataset, load_base_or_adapted_model


class OperatorProfileEntry(BaseModel):
    name: str
    cpu_time_total_ms: float
    self_cpu_time_ms: float
    calls: int


class ProfilingBenchmarkResult(BaseModel):
    configuration_label: str
    batch_size: int
    gradient_checkpointing: bool
    steps_profiled: int
    dataloader_time_ms: float
    forward_time_ms: float
    backward_time_ms: float
    optimizer_time_ms: float
    peak_rss_mb: float
    top_cpu_ops: list[OperatorProfileEntry]


def profile_training_bottlenecks(
    cfg: PostTrainingExperimentConfig,
    train_records: list[CuratedRecord],
    *,
    label: str = "baseline_profile",
    steps: int = 3,
) -> ProfilingBenchmarkResult:
    """
    Profiles real dataloader, forward, backward, and optimizer steps using torch.profiler.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_base_or_adapted_model(cfg)
    model.to(torch.device(device))
    model.train()

    ds = SupervisedCausalDataset(
        train_records[: max(4, cfg.training.per_device_batch_size * steps)],
        tokenizer,
        cfg.training.max_seq_length,
    )
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ds, batch_size=cfg.training.per_device_batch_size, shuffle=False
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.training.learning_rate,
    )

    dl_ms = 0.0
    fwd_ms = 0.0
    bwd_ms = 0.0
    opt_ms = 0.0
    peak_rss = psutil.Process().memory_info().rss / (1024.0 * 1024.0)

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=True) as prof:
        it = iter(loader)
        for _ in range(steps):
            t_dl0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            dl_ms += (time.perf_counter() - t_dl0) * 1000.0

            t_f0 = time.perf_counter()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            fwd_ms += (time.perf_counter() - t_f0) * 1000.0

            t_b0 = time.perf_counter()
            out.loss.backward()
            bwd_ms += (time.perf_counter() - t_b0) * 1000.0

            t_o0 = time.perf_counter()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_ms += (time.perf_counter() - t_o0) * 1000.0

            peak_rss = max(peak_rss, psutil.Process().memory_info().rss / (1024.0 * 1024.0))

    key_averages = sorted(
        prof.key_averages(),
        key=lambda e: getattr(e, "self_cpu_time_total", 0.0),
        reverse=True,
    )[:8]
    top_ops = [
        OperatorProfileEntry(
            name=str(evt.key),
            cpu_time_total_ms=round(float(evt.cpu_time_total) / 1000.0, 3),
            self_cpu_time_ms=round(float(evt.self_cpu_time_total) / 1000.0, 3),
            calls=int(evt.count),
        )
        for evt in key_averages
    ]

    return ProfilingBenchmarkResult(
        configuration_label=label,
        batch_size=cfg.training.per_device_batch_size,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        steps_profiled=steps,
        dataloader_time_ms=round(dl_ms, 3),
        forward_time_ms=round(fwd_ms, 3),
        backward_time_ms=round(bwd_ms, 3),
        optimizer_time_ms=round(opt_ms, 3),
        peak_rss_mb=round(peak_rss, 2),
        top_cpu_ops=top_ops,
    )


def compare_profiling_configs(
    base_cfg: PostTrainingExperimentConfig,
    train_records: list[CuratedRecord],
) -> dict[str, Any]:
    """Runs torch.profiler before/after comparison (standard vs gradient-checkpointed / larger batch)."""
    p_base = profile_training_bottlenecks(base_cfg, train_records, label="standard_bs1", steps=2)
    ckpt_cfg = base_cfg.model_copy(deep=True)
    ckpt_cfg.training.gradient_checkpointing = True
    ckpt_cfg.training.per_device_batch_size = min(4, base_cfg.training.per_device_batch_size * 2)
    p_opt = profile_training_bottlenecks(
        ckpt_cfg, train_records, label="grad_ckpt_bs2", steps=2
    )
    return {"baseline": p_base.model_dump(), "optimized": p_opt.model_dump()}
