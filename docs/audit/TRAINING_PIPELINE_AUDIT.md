# VASTCARE — Training Pipeline Audit (Phase 0)

- **Saved Adapter Training Summary (`output/qwen_telugu_qlora_adapter/training_summary.json`):**
  - `base_model`: `Qwen/Qwen2.5-3B-Instruct`
  - `quantization_type`: `NormalFloat4 (NF4) with Double Quantization`
  - `lora_rank`: `16`, `lora_alpha`: `32`, `lora_dropout`: `0.05`
  - `total_steps_executed`: `30`, `num_epochs`: `3`, `learning_rate`: `0.0002`
  - `final_train_loss`: `0.8671`, `final_eval_loss`: `0.9591`, `final_perplexity`: `2.38`
  - `random_seed`: `42`
- **No GPU Job Launched:** Zero paid compute was provisioned during Phase 0 audit.
- **Budget Policy:** Monthly compute cap **₹1,000–₹3,000/mo** enforced by `vastcare_lab/budget_preflight.py` (`user_approved=True` mandatory).
