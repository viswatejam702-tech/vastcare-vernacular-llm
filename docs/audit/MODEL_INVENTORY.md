# VASTCARE — Model Inventory (Phase 0)

| Model / Artifact | Path / ID | Verified License | Size / Params | Status |
| --- | --- | --- | --- | --- |
| Base Model | `Qwen/Qwen2.5-3B-Instruct` | Apache-2.0 (verify latest card) | ~3.09B params | Documented base |
| QLoRA Adapter | `output/qwen_telugu_qlora_adapter/` | Derived from base | `18,350,080` trainable (`0.594%`, `r=16, alpha=32`) | Saved artifact |
| GGUF Exports | `output/gguf/{fp16,q8_0,q4_k_m}.gguf` | Derived from base | `Q4_K_M`: `1.74 GB` (from summary) | Saved artifact |
| Ollama Modelfile | `output/gguf/Modelfile` | N/A | N/A | Saved artifact |

**Safety Note:** Model artifacts are **research prototypes**, not clinically validated medical devices.
