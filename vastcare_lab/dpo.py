"""
Direct Preference Optimization (DPO) module for VastCare Post-Training Lab.
Implements the exact sequence log-ratio DPO objective using a frozen reference model
and trainable policy (optionally LoRA-adapted) strictly on training preference pairs.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from research_core import set_global_seeds
from transformers import PreTrainedTokenizerBase

from .config import PostTrainingExperimentConfig
from .data_curation import PreferencePair
from .trainer import load_base_or_adapted_model


class DPOStepLog(BaseModel):
    step: int
    dpo_loss: float
    reward_accuracy: float
    reward_margin: float
    grad_norm: float


class DPORunResult(BaseModel):
    experiment_name: str
    model_name_or_path: str
    beta: float
    num_pairs: int
    steps_completed: int
    initial_loss: float
    final_loss: float
    final_reward_accuracy: float
    final_reward_margin: float
    duration_sec: float
    output_dir: str
    step_logs: list[DPOStepLog]


def _sequence_completion_logprob(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    completion: str,
    max_seq_length: int,
    device: str,
) -> torch.Tensor:
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    c_ids = tokenizer.encode(completion + (tokenizer.eos_token or ""), add_special_tokens=False)
    max_p = max(12, max_seq_length // 2)
    p_ids = p_ids[-max_p:]
    c_ids = c_ids[: max(8, max_seq_length - len(p_ids))]
    full_ids = p_ids + c_ids
    input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_tensor).logits
    # Shifted token prediction logprobs over completion region
    shift_logits = logits[:, :-1, :]
    shift_labels = input_tensor[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    comp_start = max(0, len(p_ids) - 1)
    return token_lp[:, comp_start:].sum(dim=-1).squeeze(0)


def run_dpo_experiment(
    cfg: PostTrainingExperimentConfig,
    pairs: list[PreferencePair],
    *,
    adapter_path: str | Path | None = None,
    output_dir: str | Path = "experiments/runs/dpo",
) -> DPORunResult:
    """
    Runs DPO fine-tuning on preference pairs relative to a frozen reference copy.
    """
    if not pairs:
        raise ValueError("Preference pairs list must not be empty.")
    t0 = time.perf_counter()
    set_global_seeds(cfg.preference.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    policy, tokenizer = load_base_or_adapted_model(cfg, adapter_path=adapter_path)
    # Ensure trainable parameters exist cleanly
    if not any(p.requires_grad for p in policy.parameters()):
        for name, param in policy.named_parameters():
            if "lora" in name.lower():
                param.requires_grad = True
    if not any(p.requires_grad for p in policy.parameters()):
        for param in policy.parameters():
            param.requires_grad = True

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    policy.to(torch.device(device))
    policy.train()
    ref_model.to(torch.device(device))
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=cfg.preference.learning_rate,
    )

    max_steps = cfg.preference.max_steps or len(pairs)
    step_logs: list[DPOStepLog] = []
    beta = cfg.preference.beta

    for step in range(1, max_steps + 1):
        pair = pairs[(step - 1) % len(pairs)]
        optimizer.zero_grad(set_to_none=True)

        pi_c = _sequence_completion_logprob(
            policy, tokenizer, pair.prompt, pair.chosen, cfg.preference.max_seq_length, device
        )
        pi_r = _sequence_completion_logprob(
            policy, tokenizer, pair.prompt, pair.rejected, cfg.preference.max_seq_length, device
        )
        with torch.no_grad():
            ref_c = _sequence_completion_logprob(
                ref_model, tokenizer, pair.prompt, pair.chosen, cfg.preference.max_seq_length, device
            )
            ref_r = _sequence_completion_logprob(
                ref_model, tokenizer, pair.prompt, pair.rejected, cfg.preference.max_seq_length, device
            )

        chosen_reward = beta * (pi_c - ref_c)
        rejected_reward = beta * (pi_r - ref_r)
        margin = chosen_reward - rejected_reward
        loss = -F.logsigmoid(margin)
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], max_norm=1.0
            )
        )
        optimizer.step()

        step_logs.append(
            DPOStepLog(
                step=step,
                dpo_loss=round(float(loss.item()), 6),
                reward_accuracy=1.0 if float(margin.item()) > 0.0 else 0.0,
                reward_margin=round(float(margin.item()), 6),
                grad_norm=round(grad_norm, 6),
            )
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    result = DPORunResult(
        experiment_name=f"{cfg.experiment_name}-dpo",
        model_name_or_path=cfg.model.model_name_or_path,
        beta=beta,
        num_pairs=len(pairs),
        steps_completed=len(step_logs),
        initial_loss=step_logs[0].dpo_loss,
        final_loss=step_logs[-1].dpo_loss,
        final_reward_accuracy=round(
            sum(s.reward_accuracy for s in step_logs) / len(step_logs), 4
        ),
        final_reward_margin=step_logs[-1].reward_margin,
        duration_sec=round(time.perf_counter() - t0, 4),
        output_dir=str(out_path),
        step_logs=step_logs,
    )
    (out_path / "dpo_run_result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
