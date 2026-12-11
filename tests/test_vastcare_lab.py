"""
CPU-verifiable integration & unit tests for vastcare_lab Model Post-Training Lab.
Uses local cached HF tiny model (HF_HOME=D:\\aegis_hf_cache or already cached tiny-gpt2).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from vastcare_lab.config import (
    PostTrainingExperimentConfig,
    validate_hardware_compatibility,
)
from vastcare_lab.data_curation import (
    CuratedRecord,
    audit_and_curate_existing_splits,
    deduplicate_records,
    detect_cross_split_leakage,
    deterministic_stratified_split,
    prepare_preference_pairs,
    screen_sensitive_patterns,
)
from vastcare_lab.dpo import run_dpo_experiment
from vastcare_lab.evaluator import compare_base_vs_tuned
from vastcare_lab.profiling import profile_training_bottlenecks
from vastcare_lab.trainer import (
    CheckpointCorruptedError,
    OutOfMemoryDiagnosticError,
    benchmark_inference_cpu_precision,
    run_post_training,
    verify_checkpoint_integrity,
)

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", "D:/aegis_hf_cache")


def _sample_records(n: int = 8) -> list[CuratedRecord]:
    rows = []
    for i in range(n):
        rows.append(
            CuratedRecord(
                id=f"rec_{i}",
                instruction=f"Explain clinical precaution number {i} for clean drinking water.",
                output=f"Boil water for {i + 1} minutes and store safely in a clean vessel.",
                category="health_preventive",
                language="en" if i % 2 == 0 else "te",
                source="vastcare_clinical_board",
                domain="healthcare_vastcare" if i % 2 == 0 else "general_instruction",
            )
        )
    return rows


def test_data_curation_pii_dedup_and_leakage(tmp_path: Path) -> None:
    flags = screen_sensitive_patterns("Contact patient@example.com or 9876543210 asap.")
    assert "email_pattern" in flags
    assert "phone_or_national_id_pattern" in flags

    base = _sample_records(6)
    duped = base + [base[0].model_copy(update={"id": "dup_0"})]
    kept, exact_rm, _ = deduplicate_records(duped)
    assert exact_rm == 1
    assert len(kept) == 6

    splits = deterministic_stratified_split(kept, val_ratio=0.2, test_ratio=0.2, seed=7)
    leak = detect_cross_split_leakage(splits)
    assert leak["exact_leak_count"] == 0

    # Inject intentional train -> test leakage and verify detection
    leaked = dict(splits)
    leaked["test"] = leaked["test"] + [leaked["train"][0].model_copy(update={"id": "leak_x"})]
    leak2 = detect_cross_split_leakage(leaked)
    assert leak2["exact_leak_count"] >= 1


def test_audit_existing_vastcare_splits(tmp_path: Path) -> None:
    splits, report = audit_and_curate_existing_splits(
        ROOT / "data/processed/train.jsonl",
        ROOT / "data/processed/val.jsonl",
        ROOT / "data/processed/test.jsonl",
        manifest_out=tmp_path / "manifest.json",
    )
    assert report.train_count == len(splits["train"])
    assert report.test_count == len(splits["test"])
    assert report.rejected_invalid == 0
    assert (tmp_path / "manifest.json").exists()


def test_qlora_hardware_gate_blocks_unusable_cpu() -> None:
    cfg = PostTrainingExperimentConfig(
        training={"method": "qlora"},
        quantization={"load_in_4bit": True},
    )
    with pytest.raises(RuntimeError, match="QLoRA requires"):
        validate_hardware_compatibility(cfg)


def test_real_lora_train_resume_corruption_eval_dpo_and_profiler(tmp_path: Path) -> None:
    splits, _ = audit_and_curate_existing_splits(
        ROOT / "data/processed/train.jsonl",
        ROOT / "data/processed/val.jsonl",
        ROOT / "data/processed/test.jsonl",
    )
    train_recs = splits["train"][:6]
    val_recs = splits["val"][:4]
    test_recs = splits["test"][:4]

    # 1. Simulate interrupted run at step 2
    cfg_interrupt = PostTrainingExperimentConfig(
        experiment_name="pytest-interrupt-resume",
        model={"model_name_or_path": "sshleifer/tiny-gpt2", "torch_dtype": "float32"},
        lora={"enabled": True, "r": 4, "lora_alpha": 8},
        training={
            "method": "lora",
            "output_dir": str(tmp_path / "run1"),
            "max_steps": 4,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-4,
            "max_seq_length": 96,
            "eval_every_steps": 2,
            "save_every_steps": 2,
            "fail_after_step": 2,
            "seed": 42,
        },
    )
    with pytest.raises(InterruptedError, match="Simulated worker interruption"):
        run_post_training(cfg_interrupt, train_recs, val_recs)

    ckpt_2 = tmp_path / "run1" / "checkpoint_step_2"
    manifest = verify_checkpoint_integrity(ckpt_2)
    assert manifest["global_step"] == 2

    # 2. Tamper detection on checkpoint
    bad_ckpt = tmp_path / "bad_ckpt"
    bad_ckpt.mkdir()
    for p in ckpt_2.iterdir():
        if p.is_file():
            bad_ckpt.joinpath(p.name).write_bytes(p.read_bytes())
    (bad_ckpt / "optimizer.pt").write_bytes(b"corrupted_bytes")
    with pytest.raises(CheckpointCorruptedError):
        verify_checkpoint_integrity(bad_ckpt)

    # 3. Resume cleanly to step 4
    cfg_resume = cfg_interrupt.model_copy(deep=True)
    cfg_resume.training.fail_after_step = None
    run_res = run_post_training(
        cfg_resume, train_recs, val_recs, resume_from_checkpoint=ckpt_2
    )
    assert run_res.steps_completed == 4
    assert run_res.resumed_from_checkpoint == str(ckpt_2)
    assert run_res.trainable_parameters > 0
    assert run_res.trainable_parameters < run_res.total_parameters

    # 4. Paired evaluation (Base vs LoRA) on identical examples
    cmp_rep = compare_base_vs_tuned(
        cfg_resume,
        test_recs,
        tuned_adapter_path=run_res.checkpoint_dir,
        max_new_tokens=10,
        seed=42,
    )
    assert cmp_rep.base_summary.examples_evaluated == len(test_recs)
    assert cmp_rep.tuned_summary.examples_evaluated == len(test_recs)
    assert "ci_lower" in cmp_rep.nll_paired_diff_ci
    assert "ci_upper" in cmp_rep.nll_paired_diff_ci

    # 5. DPO preference experiment
    pairs = prepare_preference_pairs(train_recs, max_pairs=4)
    dpo_res = run_dpo_experiment(
        cfg_resume,
        pairs,
        adapter_path=run_res.checkpoint_dir,
        output_dir=tmp_path / "dpo_out",
    )
    assert dpo_res.steps_completed == cfg_resume.preference.max_steps
    assert (tmp_path / "dpo_out" / "dpo_run_result.json").exists()

    # 6. Profiling & CPU quantization benchmark
    prof = profile_training_bottlenecks(cfg_resume, train_recs, steps=2)
    assert prof.steps_profiled == 2
    assert len(prof.top_cpu_ops) > 0

    q_bench = benchmark_inference_cpu_precision(
        "sshleifer/tiny-gpt2", [test_recs[0].instruction], max_new_tokens=8
    )
    assert q_bench["fp32"]["tokens_per_sec"] > 0
    assert q_bench["dynamic_int8"]["tokens_per_sec"] > 0


def test_oom_error_wrapping_contract() -> None:
    err = OutOfMemoryDiagnosticError("CUDA out of memory simulated")
    assert isinstance(err, RuntimeError)
    assert json.dumps({"msg": str(err)})


def test_vastcare_lab_web_endpoints() -> None:
    from fastapi.testclient import TestClient

    from serving.app import app

    client = TestClient(app)
    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    r_audit = client.post("/v1/lab/curate-audit")
    assert r_audit.status_code == 200
    assert r_audit.json()["cross_split_leakage_exact"] == 0

    r_study = client.get("/v1/lab/study")
    assert r_study.status_code == 200
    assert "verified_study" in r_study.json()

    r_ui = client.get("/lab")
    assert r_ui.status_code == 200
    assert "VastCare" in r_ui.text
