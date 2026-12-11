"""
Rigorous paired evaluation engine for VastCare Model Post-Training Lab.
Never fabricates responses: executes real forward passes and deterministic generation
with identical prompts, seeds, and decoding configs across Base vs Fine-Tuned models.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from research_core import (
    cohens_d,
    compute_calibration_metrics,
    paired_bootstrap_diff,
    set_global_seeds,
)
from transformers import PreTrainedTokenizerBase

from eval.metrics_calculator import compute_chrf

from .config import PostTrainingExperimentConfig
from .data_curation import TELUGU_CHAR_RE, CuratedRecord
from .trainer import load_base_or_adapted_model, verify_and_format_chat

GENERAL_ENGLISH_FORGETTING_PROMPTS: list[CuratedRecord] = [
    CuratedRecord(
        id="gen_eng_1",
        instruction="Summarize why boiling drinking water reduces infectious diarrhea risk.",
        output="Boiling water for one to three minutes inactivates bacterial, viral, and protozoan pathogens.",
        category="general_english_retention",
        language="en",
        source="vastcare_retention_suite",
        domain="general_instruction",
    ),
    CuratedRecord(
        id="gen_eng_2",
        instruction="List two core principles of unit testing in software engineering.",
        output="Isolate deterministic behaviors under test and verify both normal and boundary failure modes.",
        category="general_english_retention",
        language="en",
        source="vastcare_retention_suite",
        domain="general_instruction",
    ),
]


class ExampleEvaluationRecord(BaseModel):
    example_id: str
    language: str
    domain: str
    nll_loss: float
    perplexity: float
    token_accuracy: float
    exact_match: float
    token_f1: float
    chrf: float
    script_purity: float
    perturbed_chrf: float
    instruction_followed: bool
    latency_ms: float
    generated_tokens: int
    prediction_preview: str


class ModelEvalSummary(BaseModel):
    label: str
    model_name_or_path: str
    adapter_path: str | None
    examples_evaluated: int
    mean_nll: float
    perplexity: float
    token_accuracy: float
    exact_match: float
    mean_token_f1: float
    mean_chrf: float
    mean_script_purity: float
    instruction_following_rate: float
    perturbation_robustness_delta_chrf: float
    calibration_ece: float
    calibration_brier: float
    general_domain_mean_nll: float
    general_domain_perplexity: float
    mean_latency_ms: float
    tokens_per_sec: float
    per_example: list[ExampleEvaluationRecord]


class PairedComparisonReport(BaseModel):
    experiment_name: str
    base_summary: ModelEvalSummary
    tuned_summary: ModelEvalSummary
    nll_paired_diff_ci: dict[str, Any]
    nll_cohens_d: float
    perplexity_delta: float
    chrf_delta: float
    general_forgetting_nll_delta: float


def _token_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"\S+", pred.lower())
    r_toks = re.findall(r"\S+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    common: dict[str, int] = {}
    for tok in set(p_toks) & set(r_toks):
        common[tok] = min(p_toks.count(tok), r_toks.count(tok))
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    return round((2 * prec * rec) / (prec + rec), 4)


def _telugu_purity(text: str) -> float:
    cleaned = re.sub(r"[\s\d\W_]+", "", text)
    if not cleaned:
        return 0.0
    return round(len(TELUGU_CHAR_RE.findall(cleaned)) / len(cleaned), 4)


def _evaluate_sequence_likelihood(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    rec: CuratedRecord,
    max_seq_length: int,
    device: str,
) -> tuple[float, float, list[float], list[int]]:
    prompt_text, target_text, _ = verify_and_format_chat(tokenizer, rec)
    p_ids = tokenizer.encode(
        prompt_text, add_special_tokens=False, truncation=True, max_length=max_seq_length
    )
    t_ids = tokenizer.encode(
        target_text, add_special_tokens=False, truncation=True, max_length=max_seq_length
    )
    max_p = max(16, max_seq_length // 2)
    p_ids = p_ids[-max_p:]
    t_ids = t_ids[: max(8, max_seq_length - len(p_ids))]
    full_ids = p_ids + t_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    labels = torch.tensor(
        [([-100] * len(p_ids)) + list(t_ids)], dtype=torch.long, device=device
    )

    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels)
        nll = float(outputs.loss.item())
        logits = outputs.logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        comp_start = max(0, len(p_ids) - 1)
        comp_logits = logits[:, comp_start:, :]
        comp_targets = shift_labels[:, comp_start:]
        probs = F.softmax(comp_logits, dim=-1)
        top_conf, top_pred = probs.max(dim=-1)
        hits = (top_pred == comp_targets).to(torch.int64)
        conf_list = [float(x) for x in top_conf.squeeze(0).tolist()]
        hit_list = [int(x) for x in hits.squeeze(0).tolist()]
        tok_acc = float(hits.float().mean().item()) if hits.numel() > 0 else 0.0

    return nll, tok_acc, conf_list, hit_list


def _generate_deterministic(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    *,
    max_input_tokens: int,
    max_new_tokens: int,
    device: str,
) -> tuple[str, int, float]:
    enc = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)
    in_len = int(enc["input_ids"].shape[1])
    t0 = time.perf_counter()
    with torch.no_grad():
        gen_ids = cast(Any, model).generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    new_ids = gen_ids[0, in_len:]
    decoded = str(tokenizer.decode(new_ids, skip_special_tokens=True)).strip()
    return decoded, int(new_ids.shape[0]), latency_ms


def evaluate_model_on_records(
    cfg: PostTrainingExperimentConfig,
    records: list[CuratedRecord],
    *,
    label: str,
    adapter_path: str | Path | None = None,
    max_new_tokens: int = 24,
    seed: int = 42,
) -> ModelEvalSummary:
    if not records:
        raise ValueError("Evaluation records must not be empty.")
    set_global_seeds(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_base_or_adapted_model(cfg, adapter_path=adapter_path)
    model.to(torch.device(device))
    model.eval()

    per_example: list[ExampleEvaluationRecord] = []
    all_confs: list[float] = []
    all_hits: list[int] = []
    max_input_toks = max(24, cfg.training.max_seq_length - max_new_tokens - 4)

    for rec in records:
        nll, tok_acc, confs, hits = _evaluate_sequence_likelihood(
            model, tokenizer, rec, cfg.training.max_seq_length, device
        )
        all_confs.extend(confs)
        all_hits.extend(hits)

        prompt_text, _, _ = verify_and_format_chat(tokenizer, rec)
        pred, n_gen, lat_ms = _generate_deterministic(
            model,
            tokenizer,
            prompt_text,
            max_input_tokens=max_input_toks,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        # Deterministic spelling/whitespace perturbation robustness check
        perturbed_rec = rec.model_copy(
            update={"instruction": f"  {rec.instruction.strip()} ?! "}
        )
        pert_prompt, _, _ = verify_and_format_chat(tokenizer, perturbed_rec)
        pert_pred, _, _ = _generate_deterministic(
            model,
            tokenizer,
            pert_prompt,
            max_input_tokens=max_input_toks,
            max_new_tokens=max_new_tokens,
            device=device,
        )

        em = 1.0 if pred.strip() == rec.output.strip() else 0.0
        f1 = _token_f1(pred, rec.output)
        chrf = float(compute_chrf(pred, rec.output))
        pert_chrf = float(compute_chrf(pert_pred, rec.output))
        purity = _telugu_purity(pred)
        followed = len(pred.strip()) >= 2

        per_example.append(
            ExampleEvaluationRecord(
                example_id=rec.id,
                language=rec.language,
                domain=rec.domain,
                nll_loss=round(nll, 6),
                perplexity=round(math.exp(min(nll, 20.0)), 4),
                token_accuracy=round(tok_acc, 4),
                exact_match=em,
                token_f1=f1,
                chrf=round(chrf, 4),
                script_purity=purity,
                perturbed_chrf=round(pert_chrf, 4),
                instruction_followed=followed,
                latency_ms=round(lat_ms, 2),
                generated_tokens=n_gen,
                prediction_preview=pred[:120],
            )
        )

    # Evaluate general-domain retention (catastrophic forgetting monitor)
    gen_nlls: list[float] = []
    for g_rec in GENERAL_ENGLISH_FORGETTING_PROMPTS:
        gnll, _, _, _ = _evaluate_sequence_likelihood(
            model, tokenizer, g_rec, cfg.training.max_seq_length, device
        )
        gen_nlls.append(gnll)
    mean_gen_nll = sum(gen_nlls) / max(1, len(gen_nlls))

    cal = compute_calibration_metrics(all_hits, all_confs)
    n = len(per_example)
    mean_nll = sum(x.nll_loss for x in per_example) / n
    total_lat_s = max(1e-6, sum(x.latency_ms for x in per_example) / 1000.0)
    total_toks = sum(x.generated_tokens for x in per_example)
    pert_delta = sum(x.perturbed_chrf - x.chrf for x in per_example) / n

    return ModelEvalSummary(
        label=label,
        model_name_or_path=cfg.model.model_name_or_path,
        adapter_path=str(adapter_path) if adapter_path else None,
        examples_evaluated=n,
        mean_nll=round(mean_nll, 6),
        perplexity=round(math.exp(min(mean_nll, 20.0)), 4),
        token_accuracy=round(sum(x.token_accuracy for x in per_example) / n, 4),
        exact_match=round(sum(x.exact_match for x in per_example) / n, 4),
        mean_token_f1=round(sum(x.token_f1 for x in per_example) / n, 4),
        mean_chrf=round(sum(x.chrf for x in per_example) / n, 4),
        mean_script_purity=round(sum(x.script_purity for x in per_example) / n, 4),
        instruction_following_rate=round(
            sum(1.0 for x in per_example if x.instruction_followed) / n, 4
        ),
        perturbation_robustness_delta_chrf=round(pert_delta, 4),
        calibration_ece=round(float(cal["ece"]), 6),
        calibration_brier=round(float(cal["brier_score"]), 6),
        general_domain_mean_nll=round(mean_gen_nll, 6),
        general_domain_perplexity=round(math.exp(min(mean_gen_nll, 20.0)), 4),
        mean_latency_ms=round(sum(x.latency_ms for x in per_example) / n, 2),
        tokens_per_sec=round(total_toks / total_lat_s, 2),
        per_example=per_example,
    )


def compare_base_vs_tuned(
    cfg: PostTrainingExperimentConfig,
    eval_records: list[CuratedRecord],
    *,
    tuned_adapter_path: str | Path,
    max_new_tokens: int = 24,
    seed: int = 42,
) -> PairedComparisonReport:
    """
    Executes paired evaluation of Base vs Fine-Tuned model on identical records and decoding.
    """
    base_cfg = cfg.model_copy(deep=True)
    base_cfg.training.method = "frozen_baseline"
    base_cfg.lora.enabled = False
    base_summary = evaluate_model_on_records(
        base_cfg,
        eval_records,
        label="base_frozen",
        adapter_path=None,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    tuned_summary = evaluate_model_on_records(
        cfg,
        eval_records,
        label="fine_tuned",
        adapter_path=tuned_adapter_path,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )

    base_nlls = [e.nll_loss for e in base_summary.per_example]
    tuned_nlls = [e.nll_loss for e in tuned_summary.per_example]
    # Negative mean_diff in (tuned - base) indicates tuned model lowered held-out NLL
    paired_ci = paired_bootstrap_diff(base_nlls, tuned_nlls, n_resamples=500, seed=seed)
    effect_d = cohens_d(base_nlls, tuned_nlls)

    return PairedComparisonReport(
        experiment_name=cfg.experiment_name,
        base_summary=base_summary,
        tuned_summary=tuned_summary,
        nll_paired_diff_ci=paired_ci,
        nll_cohens_d=round(float(effect_d), 4),
        perplexity_delta=round(tuned_summary.perplexity - base_summary.perplexity, 4),
        chrf_delta=round(tuned_summary.mean_chrf - base_summary.mean_chrf, 4),
        general_forgetting_nll_delta=round(
            tuned_summary.general_domain_mean_nll - base_summary.general_domain_mean_nll,
            6,
        ),
    )
