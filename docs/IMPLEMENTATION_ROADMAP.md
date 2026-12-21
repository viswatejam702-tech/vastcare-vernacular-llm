# VASTCARE — Implementation Roadmap

## Phase 0 — Complete Audit (DONE)
- All 6 audit documents created under `docs/audit/`.
- Existing saved artifacts (`output/qwen_telugu_qlora_adapter/`, `output/gguf/`) preserved untouched.
- Live Render URL verified (`https://vastcare-vernacular-llm.onrender.com/`).

## Milestone 1 — Platform Core Extensions (NOW)
- `vastcare_lab/model_registry.py`: Open-weight model catalog, compatibility analyzer, license verification metadata.
- `vastcare_lab/budget_preflight.py`: GPU preflight check + RunPod cost estimate + hard **₹1,000–₹3,000/mo** approval gate.
- `vastcare_lab/telugu_lab.py`: Telugu/English script validation, code-mixing detector, tokenizer fragmentation metrics.
- `sdk/vastcare_client.py`: Zero-dependency Python SDK targeting live FastAPI serving endpoints.
- `tests/test_vastcare_platform.py`: Full unit test coverage for new modules.
