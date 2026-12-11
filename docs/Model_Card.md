# VastCare Post-Training Model Card (`vastcare_lab`)

## Model Summary
- **Lab Pipeline:** `vastcare_lab` (PyTorch + HuggingFace `transformers` + `peft` LoRA + DPO preference optimization)
- **Intended Use:** Reproducible post-training research, vernacular Telugu clinical/instruction adaptation studies, checkpoint fault-recovery benchmarking, and paired Base vs Fine-Tuned evaluation.
- **Target Target Architectures:** Compatible causal LMs including `Qwen/Qwen2.5-3B-Instruct` (CUDA GPU 4-bit QLoRA) and CPU-verifiable GPT-2/Llama architectures (`sshleifer/tiny-gpt2`, `distilbert/distilgpt2`).

## Verified Run Reference
Exact verified parameter counts, training/validation curves, held-out perplexitydeltas with 95% paired bootstrap CIs, calibration ECE, ablation comparisons, DPO reward margins, and CPU FP32 vs dynamic INT8 latency benchmarks are generated dynamically into:
- `reports/POST_TRAINING_REPORT.md`
- `experiments/cpu_study/study_summary.json`

## Safety, Bias & Limitations
1. **Not for Autonomous Clinical Care:** Models produced by this lab are research artifacts only and must never replace qualified medical practitioners or emergency `108` referral protocols.
2. **Corpus Scale:** Existing local JSONL splits contain dozens of curated instructions; large-scale fluency improvements require scaling reviewed clinical corpora with clinician oversight.
3. **Hardware Gating:** 4-bit NF4 QLoRA explicitly aborts unless CUDA + `bitsandbytes` are present (`validate_hardware_compatibility`), preventing silent CPU simulation from masquerading as quantized 4-bit fine-tuning.
