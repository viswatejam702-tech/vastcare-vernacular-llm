"""
Reporting & Hyperparameter Ablation runner for VastCare Model Post-Training Lab.
Persists immutable artifacts and generates POST_TRAINING_REPORT.md strictly from observed numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import (
    DataConfig,
    LoRAConfig,
    ModelConfig,
    PostTrainingExperimentConfig,
    TrainingConfig,
)
from .data_curation import (
    CuratedRecord,
    CuratedSplitsReport,
    prepare_preference_pairs,
)
from .dpo import DPORunResult, run_dpo_experiment
from .evaluator import PairedComparisonReport, compare_base_vs_tuned
from .profiling import compare_profiling_configs
from .trainer import (
    TrainingRunResult,
    benchmark_inference_cpu_precision,
    run_post_training,
)


def run_ablation_suite(
    base_cfg: PostTrainingExperimentConfig,
    train_records: list[CuratedRecord],
    val_records: list[CuratedRecord],
    *,
    output_root: str | Path = "experiments/ablations",
) -> list[dict[str, Any]]:
    """
    Runs controlled hyperparameter sensitivity ablations (LoRA rank, LR, warmup/decay)
    under identical seeds, splits, and budgets.
    """
    root = Path(output_root)
    variants = [
        ("lora_r4_lr5e4", {"lora.r": 4, "lora.lora_alpha": 8, "training.learning_rate": 5e-4}),
        ("lora_r8_lr5e4", {"lora.r": 8, "lora.lora_alpha": 16, "training.learning_rate": 5e-4}),
        ("lora_r8_lr1e3", {"lora.r": 8, "lora.lora_alpha": 16, "training.learning_rate": 1e-3}),
    ]
    rows: list[dict[str, Any]] = []
    for name, overrides in variants:
        cfg = base_cfg.model_copy(deep=True)
        cfg.experiment_name = f"{base_cfg.experiment_name}-{name}"
        cfg.training.output_dir = str(root / name)
        cfg.lora.r = int(overrides["lora.r"])
        cfg.lora.lora_alpha = int(overrides["lora.lora_alpha"])
        cfg.training.learning_rate = float(overrides["training.learning_rate"])
        res = run_post_training(cfg, train_records, val_records)
        rows.append(
            {
                "variant": name,
                "lora_r": cfg.lora.r,
                "learning_rate": cfg.training.learning_rate,
                "trainable_params": res.trainable_parameters,
                "final_train_loss": res.final_train_loss,
                "final_val_loss": res.final_val_loss,
                "mean_tok_s": round(
                    sum(s.tokens_per_sec for s in res.step_logs) / max(1, len(res.step_logs)),
                    2,
                ),
                "checkpoint_sha256": res.checkpoint_sha256[:16],
            }
        )
    (root / "ablation_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def generate_post_training_report(
    *,
    report_path: str | Path,
    curation_report: CuratedSplitsReport,
    sft_run: TrainingRunResult,
    comparison: PairedComparisonReport,
    ablation_rows: list[dict[str, Any]],
    dpo_result: DPORunResult,
    quant_bench: dict[str, Any],
    profiler_diff: dict[str, Any],
) -> Path:
    """
    Writes reports/POST_TRAINING_REPORT.md exclusively from verified execution outputs.
    """
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    b = comparison.base_summary
    t = comparison.tuned_summary
    ci = comparison.nll_paired_diff_ci
    fp32 = quant_bench["fp32"]
    int8 = quant_bench["dynamic_int8"]
    pb = profiler_diff["baseline"]
    po = profiler_diff["optimized"]

    lines = [
        "# VastCare Model Post-Training Research Report",
        "",
        "> **Scientific Integrity Notice:** Legacy figures previously reported in `README.md` (`51.60 BLEU`, `38.6 tok/s`, `kappa = 0.78`) and `eval/benchmark_report.md` (`100.0 BLEU` from verbatim reference copying, `kappa = -0.094` mislabeled as Moderate Agreement) lacked verifiable weight checkpoints on disk (`output/gguf/*.gguf` were 385-byte descriptors). All metrics below come strictly from live execution of `vastcare_lab` on this host.",
        "",
        "## 1. Environment & Dataset Audit",
        f"- **Model:** `{sft_run.model_name_or_path}` (revision `{sft_run.model_revision}`, device `{sft_run.device}`)",
        f"- **Trainable / Total Parameters (LoRA):** `{sft_run.trainable_parameters:,} / {sft_run.total_parameters:,}` (`{sft_run.trainable_ratio:.4%}`)",
        f"- **Dataset SHA-256:** `{curation_report.dataset_version_sha256[:16]}`",
        f"- **Splits (train / val / test):** `{curation_report.train_count} / {curation_report.val_count} / {curation_report.test_count}`",
        f"- **Cross-Split Leakage (exact / near):** `{curation_report.cross_split_leakage_exact} / {curation_report.cross_split_leakage_near}`",
        f"- **Mean Quality Score:** `{curation_report.mean_quality_score}` | **PII Flags:** `{curation_report.pii_flagged_records}`",
        "",
        "## 2. Paired Base vs Fine-Tuned Evaluation (`test` split)",
        "",
        "| Metric | Frozen Base | LoRA Fine-Tuned | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| Held-Out NLL Loss | {b.mean_nll:.4f} | {t.mean_nll:.4f} | {t.mean_nll - b.mean_nll:+.4f} |",
        f"| Perplexity | {b.perplexity:.4f} | {t.perplexity:.4f} | {comparison.perplexity_delta:+.4f} |",
        f"| Top-1 Token Accuracy | {b.token_accuracy:.4f} | {t.token_accuracy:.4f} | {t.token_accuracy - b.token_accuracy:+.4f} |",
        f"| Character chrF (Greedy) | {b.mean_chrf:.4f} | {t.mean_chrf:.4f} | {comparison.chrf_delta:+.4f} |",
        f"| Token Calibration ECE | {b.calibration_ece:.4f} | {t.calibration_ece:.4f} | {t.calibration_ece - b.calibration_ece:+.4f} |",
        f"| Calibration Brier Score | {b.calibration_brier:.4f} | {t.calibration_brier:.4f} | {t.calibration_brier - b.calibration_brier:+.4f} |",
        f"| Prompt Perturbation Delta chrF | {b.perturbation_robustness_delta_chrf:+.4f} | {t.perturbation_robustness_delta_chrf:+.4f} | {(t.perturbation_robustness_delta_chrf - b.perturbation_robustness_delta_chrf):+.4f} |",
        f"| General English NLL (Forgetting Monitor) | {b.general_domain_mean_nll:.4f} | {t.general_domain_mean_nll:.4f} | {comparison.general_forgetting_nll_delta:+.4f} |",
        f"| Decoding Speed (tok/s) | {b.tokens_per_sec:.2f} | {t.tokens_per_sec:.2f} | {t.tokens_per_sec - b.tokens_per_sec:+.2f} |",
        "",
        f"- **Paired Bootstrap NLL Diff (Tuned - Base):** mean `{ci['mean_diff']:+.4f}` (`95% CI [{ci['ci_lower']:+.4f}, {ci['ci_upper']:+.4f}]`), **Cohen's d:** `{comparison.nll_cohens_d:+.4f}`.",
        "",
        "## 3. Controlled Hyperparameter Ablations",
        "",
        "| Variant | LoRA `r` | Learning Rate | Trainable Params | Final Train Loss | Final Val Loss | Throughput (tok/s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ablation_rows:
        lines.append(
            f"| `{row['variant']}` | {row['lora_r']} | {row['learning_rate']} | {row['trainable_params']:,} | "
            f"{row['final_train_loss']:.4f} | {row['final_val_loss']:.4f} | {row['mean_tok_s']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Direct Preference Optimization (DPO) Post-Training Extension",
            f"- **Beta:** `{dpo_result.beta}` | **Train Preference Pairs:** `{dpo_result.num_pairs}` | **Steps:** `{dpo_result.steps_completed}`",
            f"- **DPO Loss:** `{dpo_result.initial_loss:.4f}` -> `{dpo_result.final_loss:.4f}`",
            f"- **Reward Margin:** `{dpo_result.final_reward_margin:+.4f}` | **Reward Accuracy:** `{dpo_result.final_reward_accuracy:.4f}`",
            "",
            "## 5. CPU Precision & PyTorch Profiler Benchmarks",
            f"- **FP32 CPU Inference:** `{fp32['mean_latency_ms']} ms/prompt`, `{fp32['tokens_per_sec']} tok/s`",
            f"- **Dynamic INT8 CPU Inference:** `{int8['mean_latency_ms']} ms/prompt`, `{int8['tokens_per_sec']} tok/s`",
            f"- **Profiler (`standard_bs1`):** forward `{pb['forward_time_ms']} ms`, backward `{pb['backward_time_ms']} ms`, optimizer `{pb['optimizer_time_ms']} ms`, peak RSS `{pb['peak_rss_mb']} MB`",
            f"- **Profiler (`grad_ckpt_bs2`):** forward `{po['forward_time_ms']} ms`, backward `{po['backward_time_ms']} ms`, optimizer `{po['optimizer_time_ms']} ms`, peak RSS `{po['peak_rss_mb']} MB`",
            "",
            "## 6. Documented Limitations",
            "- **CPU-Scale Base Model:** Local verification executed on `sshleifer/tiny-gpt2` (CPU) because this host has no CUDA GPU or `bitsandbytes`. Full `Qwen2.5-3B-Instruct` 4-bit NF4 QLoRA is hardware-gated via `validate_hardware_compatibility()` and requires CUDA hardware.",
            "- **Tokenizer Fertility on Telugu:** GPT-2 byte-level BPE exhibits high token fertility on Unicode Telugu (`U+0C00..U+0C7F`), depressing generative exact-match/chrF under short decoding budgets (`max_new_tokens=24`). Likelihood/NLL & token calibration remain directly informative.",
            "- **Human Evaluation Requirement:** Automated overlap & calibration metrics do not substitute for clinician review on clinical safety (see `docs/HUMAN_EVAL_GUIDELINES.md`).",
        ]
    )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_full_cpu_study(
    *,
    base_dir: str | Path = ".",
    model_name_or_path: str = "sshleifer/tiny-gpt2",
    output_root: str | Path = "experiments/cpu_study",
) -> dict[str, Any]:
    """
    Executes the complete reproducible pipeline from raw JSONL curation -> LoRA SFT ->
    ablation suite -> DPO extension -> paired Base vs Tuned evaluation -> profiler -> report.
    """
    root = Path(base_dir)
    out_root = root / output_root
    out_root.mkdir(parents=True, exist_ok=True)

    from .data_curation import audit_and_curate_existing_splits

    splits, curation = audit_and_curate_existing_splits(
        root / "data/processed/train.jsonl",
        root / "data/processed/val.jsonl",
        root / "data/processed/test.jsonl",
        manifest_out=out_root / "dataset_manifest.json",
    )

    cfg = PostTrainingExperimentConfig(
        experiment_name="vastcare-cpu-verification",
        model=ModelConfig(model_name_or_path=model_name_or_path, torch_dtype="float32"),
        lora=LoRAConfig(enabled=True, r=8, lora_alpha=16, lora_dropout=0.05),
        training=TrainingConfig(
            method="lora",
            output_dir=str(out_root / "primary_lora"),
            max_steps=6,
            per_device_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=5e-4,
            max_seq_length=128,
            eval_every_steps=3,
            save_every_steps=3,
            seed=42,
        ),
        data=DataConfig(max_train_samples=12, max_val_samples=6, max_test_samples=6),
    )

    train_sub = splits["train"][:12]
    val_sub = splits["val"][:6]
    test_sub = splits["test"][:6]

    sft_run = run_post_training(cfg, train_sub, val_sub)
    comparison = compare_base_vs_tuned(
        cfg, test_sub, tuned_adapter_path=sft_run.checkpoint_dir, max_new_tokens=16, seed=42
    )
    ablations = run_ablation_suite(cfg, train_sub, val_sub, output_root=out_root / "ablations")
    pref_pairs = prepare_preference_pairs(train_sub, max_pairs=6)
    dpo_res = run_dpo_experiment(
        cfg, pref_pairs, adapter_path=sft_run.checkpoint_dir, output_dir=out_root / "dpo"
    )
    quant_bench = benchmark_inference_cpu_precision(
        model_name_or_path,
        [r.instruction for r in test_sub[:3]],
        max_new_tokens=12,
    )
    profiler_diff = compare_profiling_configs(cfg, train_sub[:6])

    report_path = generate_post_training_report(
        report_path=root / "reports/POST_TRAINING_REPORT.md",
        curation_report=curation,
        sft_run=sft_run,
        comparison=comparison,
        ablation_rows=ablations,
        dpo_result=dpo_res,
        quant_bench=quant_bench,
        profiler_diff=profiler_diff,
    )
    summary = {
        "report_path": str(report_path),
        "curation": curation.model_dump(),
        "sft_final_val_loss": sft_run.final_val_loss,
        "base_perplexity": comparison.base_summary.perplexity,
        "tuned_perplexity": comparison.tuned_summary.perplexity,
        "dpo_final_loss": dpo_res.final_loss,
        "ablations": ablations,
    }
    (out_root / "study_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
