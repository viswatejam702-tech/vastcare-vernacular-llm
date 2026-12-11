# Dataset Provenance & Licensing Registry

This document establishes traceable provenance and license boundaries for datasets used inside **VastCare Model Post-Training Research Lab**.

## 1. Source Registry

| Source Identifier | Origin & Construction | License | Usage Restrictions |
| :--- | :--- | :--- | :--- |
| `vastcare_clinical_board` | Synthetic clinician-written rural Telugu healthcare & telemedicine triage instructions grounded in public MoHFW, ICMR, NACO, and AHA protocols. Zero real patient PHI. | `CC-BY-4.0` (Research & Educational) | Not cleared as a regulated diagnostic medical device. |
| `alpaca_translated_filtered` | Telugu-translated & quality-filtered general/health instructions originally adapted from Alpaca-style instruction prompts. | `CC-BY-NC-4.0` (Upstream Alpaca non-commercial term inherited) | Non-commercial research use unless swapped for an Apache-2.0 / commercial instruction dataset. |
| `vastcare_retention_suite` | Internal English general-instruction control prompts (`vastcare_lab.evaluator.GENERAL_ENGLISH_FORGETTING_PROMPTS`) used strictly for catastrophic-forgetting measurement. | `Apache-2.0` / Project Internal | Evaluation-only; excluded from training and preference pairs. |

## 2. Safeguards Enforced by `vastcare_lab.data_curation`
1. **Strict Split Hygiene:** `test.jsonl` is isolated from SFT training, LoRA rank selection, hyperparameter tuning, and DPO preference pair generation.
2. **Cross-Split Leakage Detection:** `detect_cross_split_leakage()` audits both exact normalized prompt overlap and 4-gram character Jaccard similarity (`>= 0.82`) across `train/val`, `train/test`, and `val/test`.
3. **Sensitive-Data Screening:** `screen_sensitive_patterns()` flags email addresses, 10-digit Indian phone numbers / 12-digit national IDs, and API token prefixes before training ingestion.
4. **Immutable Versioning:** `audit_and_curate_existing_splits()` hashes each split with SHA-256 and records `dataset_version_sha256` alongside every experiment manifest.
