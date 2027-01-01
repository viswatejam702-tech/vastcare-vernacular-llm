# VastCare Training Policy

1. **Zero Contamination:** Never train on `EVALUATION_ONLY` datasets (`in22_gen`, `in22_conv`, `flores_200`, `belebele`, `fleurs`). Run `check_benchmark_contamination()` before every fine-tuning launch.
2. **Temperature Balancing:** Use `P(lang) ∝ N(lang)^alpha` (`compute_temperature_sampling`) so English never overwhelms Telugu or other low-resource Indic languages.
3. **Token-Cost Control:** Apply `compact_prompt_budget()` to trim redundant context whitespace and cap oversized RAG chunks before invoking paid LLM APIs.
4. **Hardware Gate:** Verify CUDA/VRAM availability before starting LoRA/QLoRA runs; never simulate training progress on free-tier CPU hosting.
5. **Approval Gate:** Require explicit owner approval before paid cloud GPU jobs, production model replacement, or commercial release with non-commercial/unclear licences.
