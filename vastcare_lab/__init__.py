"""
vastcare_lab: Rigorous Model Post-Training Research Lab built on VastCare.
"""

from __future__ import annotations

from .config import (
    DataConfig,
    LoRAConfig,
    ModelConfig,
    PostTrainingExperimentConfig,
    PreferenceConfig,
    QuantizationConfig,
    TrainingConfig,
    validate_hardware_compatibility,
)

__version__ = "0.2.0"

__all__ = [
    "DataConfig",
    "LoRAConfig",
    "ModelConfig",
    "PostTrainingExperimentConfig",
    "PreferenceConfig",
    "QuantizationConfig",
    "TrainingConfig",
    "__version__",
    "validate_hardware_compatibility",
]
