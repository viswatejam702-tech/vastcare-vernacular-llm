# VASTCARE — Dataset Audit (Phase 0)

- **Observed Training Run Size (`output/qwen_telugu_qlora_adapter/training_summary.json`):** `train_samples = 16`, `val_samples = 3`.
- **Limitation:** 16 train / 3 validation examples is a **smoke/prototype run**, insufficient for production clinical claims.
- **Healthcare Privacy Boundary:** Never train on real patient PHI without lawful authority, consent, and rigorous de-identification.
- **Quality Gates:** Telugu Unicode script range `U+0C00–U+0C7F`, code-mixing ratio, length bounds, and deduplication are formalized in `vastcare_lab/telugu_lab.py`.
