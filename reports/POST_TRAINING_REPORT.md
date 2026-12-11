# VastCare Model Post-Training Research Report

> **Scientific Integrity Notice:** Legacy figures previously reported in `README.md` (`51.60 BLEU`, `38.6 tok/s`, `kappa = 0.78`) and `eval/benchmark_report.md` (`100.0 BLEU` from verbatim reference copying, `kappa = -0.094` mislabeled as Moderate Agreement) lacked verifiable weight checkpoints on disk (`output/gguf/*.gguf` were 385-byte descriptors). All metrics below come strictly from live execution of `vastcare_lab` on this host.

## 1. Environment & Dataset Audit
- **Model:** `sshleifer/tiny-gpt2` (revision `main`, device `cpu`)
- **Trainable / Total Parameters (LoRA):** `352 / 103,066` (`0.3415%`)
- **Dataset SHA-256:** `d94f8aeb8ae2ddfc`
- **Splits (train / val / test):** `16 / 3 / 3`
- **Cross-Split Leakage (exact / near):** `0 / 0`
- **Mean Quality Score:** `0.9863` | **PII Flags:** `0`

## 2. Paired Base vs Fine-Tuned Evaluation (`test` split)

| Metric | Frozen Base | LoRA Fine-Tuned | Delta |
| :--- | ---: | ---: | ---: |
| Held-Out NLL Loss | 10.8251 | 10.8251 | -0.0000 |
| Perplexity | 50265.5384 | 50264.5834 | -0.9550 |
| Top-1 Token Accuracy | 0.0000 | 0.0000 | +0.0000 |
| Character chrF (Greedy) | 0.0000 | 0.0000 | +0.0000 |
| Token Calibration ECE | 0.0000 | 0.0000 | +0.0000 |
| Calibration Brier Score | 0.0000 | 0.0000 | +0.0000 |
| Prompt Perturbation Delta chrF | +0.0000 | +0.0000 | +0.0000 |
| General English NLL (Forgetting Monitor) | 10.8277 | 10.8277 | +0.0000 |
| Decoding Speed (tok/s) | 93.91 | 161.28 | +67.37 |

- **Paired Bootstrap NLL Diff (Tuned - Base):** mean `-0.0000` (`95% CI [-0.0001, +0.0000]`), **Cohen's d:** `-0.3366`.

## 3. Controlled Hyperparameter Ablations

| Variant | LoRA `r` | Learning Rate | Trainable Params | Final Train Loss | Final Val Loss | Throughput (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lora_r4_lr5e4` | 4 | 0.0005 | 176 | 10.8248 | 10.8244 | 3698.54 |
| `lora_r8_lr5e4` | 8 | 0.0005 | 352 | 10.8241 | 10.8243 | 3535.65 |
| `lora_r8_lr1e3` | 8 | 0.001 | 352 | 10.8239 | 10.8243 | 2460.61 |

## 4. Direct Preference Optimization (DPO) Post-Training Extension
- **Beta:** `0.1` | **Train Preference Pairs:** `6` | **Steps:** `6`
- **DPO Loss:** `0.6879` -> `0.7006`
- **Reward Margin:** `-0.0150` | **Reward Accuracy:** `0.3333`

## 5. CPU Precision & PyTorch Profiler Benchmarks
- **FP32 CPU Inference:** `52.45 ms/prompt`, `228.8 tok/s`
- **Dynamic INT8 CPU Inference:** `73.86 ms/prompt`, `162.47 tok/s`
- **Profiler (`standard_bs1`):** forward `161.054 ms`, backward `124.566 ms`, optimizer `10.084 ms`, peak RSS `671.26 MB`
- **Profiler (`grad_ckpt_bs2`):** forward `153.234 ms`, backward `198.274 ms`, optimizer `10.38 ms`, peak RSS `878.23 MB`

## 6. Documented Limitations
- **CPU-Scale Base Model:** Local verification executed on `sshleifer/tiny-gpt2` (CPU) because this host has no CUDA GPU or `bitsandbytes`. Full `Qwen2.5-3B-Instruct` 4-bit NF4 QLoRA is hardware-gated via `validate_hardware_compatibility()` and requires CUDA hardware.
- **Tokenizer Fertility on Telugu:** GPT-2 byte-level BPE exhibits high token fertility on Unicode Telugu (`U+0C00..U+0C7F`), depressing generative exact-match/chrF under short decoding budgets (`max_new_tokens=24`). Likelihood/NLL & token calibration remain directly informative.
- **Human Evaluation Requirement:** Automated overlap & calibration metrics do not substitute for clinician review on clinical safety (see `docs/HUMAN_EVAL_GUIDELINES.md`).
