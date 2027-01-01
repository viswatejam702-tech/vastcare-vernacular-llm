# VastCare Dataset Catalogue

Source of truth: [`configs/datasets/registry.yaml`](../../configs/datasets/registry.yaml).

- **Pretraining (Streaming Only):** `sangraha` (~251B tokens / ~705 GB — never download in full).
- **Instruction SFT:** `aya_dataset` (Apache-2.0), `indic_align` (subset-level audit required).
- **Translation:** `bpcc` (CC-BY-4.0), `samanantar` (CC-BY-NC-4.0 — **QUARANTINED_NON_COMMERCIAL**).
- **Speech:** `common_voice` (CC0-1.0), `indicvoices_r` (**QUARANTINED** pending release terms), `fleurs` (**EVALUATION_ONLY**).
- **Research & Domain RAG:** `pmc_oa`, `data_gov_in`, `openalex`, `arxiv`, `crossref`, `mimic_iv` (**QUARANTINED** credentialed DUA).
- **Held-Out Evaluation-Only (Never Train):** `in22_gen`, `in22_conv`, `flores_200`, `belebele`, `fleurs`.
