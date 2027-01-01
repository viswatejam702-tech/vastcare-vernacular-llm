# VastCare V2 — Open-Source Repository Registry

> Source of truth: [`configs/integrations.yaml`](../../configs/integrations.yaml). Repositories are **not** blindly cloned into production; only verified, needed packages are installed. Commit hashes are left unpinned for external candidates until actually installed and audited.

| # | Repository | Category | Licence | Status | Intended Use |
|---|---|---|---|---|---|
| 1 | [AI4Bharat/IndicLLMSuite](https://github.com/AI4Bharat/IndicLLMSuite) | Indic Data | MIT / dataset-specific | `PLANNED_DATASET_SOURCE` | Sangraha / IndicAlign curation |
| 2 | [AI4Bharat/IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) | Indic NLP | MIT | `PLANNED` | Indic translation alignment |
| 3 | [AI4Bharat/indicnlp_catalog](https://github.com/AI4Bharat/indicnlp_catalog) | Indic Data | Verify per asset | `PLANNED_REFERENCE` | Dataset catalog discovery |
| 4 | [AI4Bharat/IndicConformerASR](https://github.com/AI4Bharat/IndicConformerASR) | Speech | MIT | `PLANNED_GPU` | Multilingual ASR |
| 5 | [AI4Bharat/Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) | Speech | Verify weights | `PLANNED_GPU` | Indic TTS synthesis |
| 6 | [AI4Bharat/IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) | Speech Data | Verify per asset | `PLANNED_DATASET_SOURCE` | Indic speech evaluation |
| 7 | [AI4Bharat/Anudesh](https://github.com/AI4Bharat/Anudesh) | Data Tooling | MIT | `PLANNED_REFERENCE` | Annotation workflows |
| 8 | [AI4Bharat/Shoonya](https://github.com/AI4Bharat/Shoonya) | Data Tooling | MIT | `PLANNED_REFERENCE` | Human review UI patterns |
| 9 | [huggingface/transformers](https://github.com/huggingface/transformers) | Training | Apache-2.0 | **`INTEGRATED`** | Base model & tokenizer loading |
| 10 | [huggingface/peft](https://github.com/huggingface/peft) | Training | Apache-2.0 | **`INTEGRATED`** | LoRA / QLoRA adapters |
| 11 | [huggingface/trl](https://github.com/huggingface/trl) | Training | Apache-2.0 | `PLANNED_GPU` | SFT / DPO training |
| 12 | [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Training | MIT | `PLANNED_GPU` | NF4 4-bit quantization (CUDA) |
| 13 | [unslothai/unsloth](https://github.com/unslothai/unsloth) | Training | Apache-2.0 | `EVALUATED_OPTIONAL` | Fast single-GPU LoRA kernels |
| 14 | [axolotl-ai-cloud/axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Training | Apache-2.0 | `EVALUATED_OPTIONAL` | Multi-GPU fine-tuning configs |
| 15 | [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Training | Apache-2.0 | `EVALUATED_OPTIONAL` | SFT/DPO reference trainer |
| 16 | [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning) | Training | Apache-2.0 | `EVALUATED_OPTIONAL` | Distributed trainer option |
| 17 | [FlagOpen/FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) | Retrieval | MIT | `PLANNED_GPU` | BGE-M3 dense+sparse+rerank |
| 18 | [UKPLab/sentence-transformers](https://github.com/UKPLab/sentence-transformers) | Retrieval | Apache-2.0 | `PLANNED` | Multilingual embeddings |
| 19 | [qdrant/qdrant](https://github.com/qdrant/qdrant) | Vector DB | Apache-2.0 | `CONFIG_READY_ENV` | Configured via `QDRANT_URL` |
| 20 | [pgvector/pgvector](https://github.com/pgvector/pgvector) | Vector DB | PostgreSQL | `ALTERNATIVE_EVALUATED` | Single-DB Postgres option |
| 21 | [deepset-ai/haystack](https://github.com/deepset-ai/haystack) | RAG | Apache-2.0 | `EVALUATED_OPTIONAL` | Pipeline reference |
| 22 | [run-llama/llama_index](https://github.com/run-llama/llama_index) | RAG | MIT | `EVALUATED_OPTIONAL` | Chunking reference |
| 23 | [unclecode/crawl4ai](https://github.com/unclecode/crawl4ai) | Research | Apache-2.0 | `CONFIG_READY_ENV` | Configured via `CRAWL4AI_BASE_URL` |
| 24 | [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Evaluation | MIT | `PLANNED` | Standardized benchmarks |
| 25 | [explodinggradients/ragas](https://github.com/explodinggradients/ragas) | Evaluation | Apache-2.0 | `PLANNED` | RAG faithfulness metrics |
| 26 | [confident-ai/deepeval](https://github.com/confident-ai/deepeval) | Evaluation | Apache-2.0 | `EVALUATED_OPTIONAL` | Eval suite candidate |
| 27 | [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | Security Eval | MIT | `PLANNED` | Prompt-injection red-team |
| 28 | [NVIDIA-NeMo/Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) | Guardrails | Apache-2.0 | `EVALUATED_OPTIONAL` | Programmable dialog rails |
| 29 | [microsoft/presidio](https://github.com/microsoft/presidio) | Privacy | MIT | `PLANNED` | NER-based PII detection |
| 30 | [guardrails-ai/guardrails](https://github.com/guardrails-ai/guardrails) | Guardrails | Apache-2.0 | `EVALUATED_OPTIONAL` | Output validation rails |
