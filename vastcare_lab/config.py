"""
Typed experiment configurations and hardware compatibility checks for VastCare Lab.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from pydantic import BaseModel, Field, model_validator
from research_core import config_sha256


class ModelConfig(BaseModel):
    model_name_or_path: str = "sshleifer/tiny-gpt2"
    revision: str = "main"
    torch_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    trust_remote_code: bool = False
    use_cache: bool = False


class LoRAConfig(BaseModel):
    enabled: bool = True
    r: int = Field(default=8, ge=1, le=256)
    lora_alpha: int = Field(default=16, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] | None = None


class QuantizationConfig(BaseModel):
    load_in_4bit: bool = False
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"


class TrainingConfig(BaseModel):
    method: Literal["frozen_baseline", "sft", "lora", "qlora"] = "lora"
    output_dir: str = "experiments/runs/default"
    num_epochs: int = Field(default=1, ge=1, le=100)
    max_steps: int | None = Field(default=None, ge=1)
    per_device_batch_size: int = Field(default=2, ge=1, le=256)
    gradient_accumulation_steps: int = Field(default=2, ge=1, le=256)
    learning_rate: float = Field(default=5e-4, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    lr_scheduler_type: Literal["cosine", "linear", "constant"] = "cosine"
    max_seq_length: int = Field(default=192, ge=32, le=8192)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    gradient_checkpointing: bool = False
    mixed_precision: Literal["none", "fp16", "bf16"] = "none"
    eval_every_steps: int = Field(default=4, ge=1)
    save_every_steps: int = Field(default=4, ge=1)
    seed: int = 42
    fail_after_step: int | None = Field(default=None, ge=1)


class PreferenceConfig(BaseModel):
    beta: float = Field(default=0.1, gt=0.0, le=5.0)
    num_epochs: int = Field(default=1, ge=1, le=50)
    max_steps: int | None = Field(default=6, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0, lt=1.0)
    batch_size: int = Field(default=2, ge=1, le=64)
    max_seq_length: int = Field(default=160, ge=32, le=4096)
    seed: int = 42


class DataConfig(BaseModel):
    train_file: str = "data/processed/train.jsonl"
    val_file: str = "data/processed/val.jsonl"
    test_file: str = "data/processed/test.jsonl"
    max_train_samples: int | None = Field(default=None, ge=1)
    max_val_samples: int | None = Field(default=None, ge=1)
    max_test_samples: int | None = Field(default=None, ge=1)


class PostTrainingExperimentConfig(BaseModel):
    experiment_name: str = "vastcare-post-training-exp"
    research_question: str = (
        "Does parameter-efficient post-training improve held-out Telugu likelihood "
        "and script fidelity without degrading general instruction perplexity?"
    )
    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    preference: PreferenceConfig = Field(default_factory=PreferenceConfig)
    data: DataConfig = Field(default_factory=DataConfig)

    @model_validator(mode="after")
    def _validate_method_constraints(self) -> PostTrainingExperimentConfig:
        if self.training.method == "qlora" and not self.quantization.load_in_4bit:
            raise ValueError("method='qlora' requires quantization.load_in_4bit=True.")
        if self.training.method == "sft" and self.lora.enabled:
            # SFT updates full model weights; disable LoRA explicitly for clarity.
            self.lora.enabled = False
        return self

    def config_hash(self) -> str:
        return config_sha256(self.model_dump())

    def to_yaml(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            yaml.safe_dump(self.model_dump(), sort_keys=True, allow_unicode=True),
            encoding="utf-8",
        )
        return out

    @classmethod
    def from_yaml(cls, path: str | Path) -> PostTrainingExperimentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def validate_hardware_compatibility(cfg: PostTrainingExperimentConfig) -> dict[str, Any]:
    """
    Validates hardware & library readiness before starting training.
    Raises RuntimeError when QLoRA/4-bit CUDA or unsupported mixed precision is requested on CPU.
    """
    cuda_ok = torch.cuda.is_available()
    bnb_installed = importlib.util.find_spec("bitsandbytes") is not None
    peft_installed = importlib.util.find_spec("peft") is not None

    if cfg.training.method == "qlora":
        if not cuda_ok:
            raise RuntimeError(
                "QLoRA requires CUDA GPU execution, but torch.cuda.is_available() is False. "
                "Use training.method='lora' or 'sft' on CPU."
            )
        if not bnb_installed:
            raise RuntimeError(
                "QLoRA requires bitsandbytes, which is not installed in this environment. "
                "Install bitsandbytes on a CUDA host or use training.method='lora'."
            )

    if cfg.training.method == "lora" and not peft_installed:
        raise RuntimeError("LoRA training requested, but 'peft' is not installed.")

    if cfg.training.mixed_precision == "fp16" and not cuda_ok:
        raise RuntimeError(
            "mixed_precision='fp16' is unsupported for CPU training in PyTorch; use 'none' or 'bf16' where supported."
        )

    return {
        "cuda_available": cuda_ok,
        "bitsandbytes_installed": bnb_installed,
        "peft_installed": peft_installed,
        "device": "cuda" if cuda_ok else "cpu",
        "config_sha256": hashlib.sha256(cfg.config_hash().encode("utf-8")).hexdigest()[:16],
    }
