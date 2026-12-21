# VASTCARE — Architecture Audit (Phase 0)

**Date:** 2026-12-21  
**Repository:** `VTR/vernacular-telugu-llm/`  
**Live Deployment:** `https://vastcare-vernacular-llm.onrender.com/` (**HTTP 200**, 56,435 bytes)

## Verified Existing Architecture
| Component | Path | Status |
| --- | --- | --- |
| FastAPI Serving & Web Studio | `serving/app.py`, `serving/guardrails.py`, `web/` | **Implemented & Live** |
| QLoRA Training Pipeline | `training/train_qlora.py`, `training/configs/qwen_3b_telugu_qlora.yaml` | **Implemented** |
| Post-Training Lab Package | `vastcare_lab/{cli,config,data_curation,dpo,evaluator,profiling,reporting,trainer}.py` | **Implemented** |
| Data Curation Pipeline | `data/data_pipeline.py`, `data/raw/`, `data/processed/`, `data/benchmarks/` | **Implemented** |
| Export & Quantization | `export/export_quantize.py`, `export/edge_benchmarker.py` | **Implemented** |
| Saved Artifacts | `output/qwen_telugu_qlora_adapter/`, `output/gguf/` | **Present** (see Dataset & Training audits) |
| Model Registry & Compatibility Analyzer | Missing dedicated module | **Adding `vastcare_lab/model_registry.py`** |
| GPU Preflight & Budget Gate (₹1k–₹3k/mo) | Missing dedicated guard | **Adding `vastcare_lab/budget_preflight.py`** |
| Telugu / Multilingual Lab & Fragmentation | Scattered checks | **Adding `vastcare_lab/telugu_lab.py`** |
| Python SDK (`VastCare`) | Missing dedicated client | **Adding `sdk/vastcare_client.py`** |
