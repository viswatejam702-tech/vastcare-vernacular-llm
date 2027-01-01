# VastCare Dataset Provenance & Lineage Policy

1. Every cleaned training sample preserves `source_dataset`, `licence`, `language`, and `content_hash` (SHA-256).
2. `trust_remote_code` remains disabled (`false`) by default in `configs/datasets/registry.yaml`.
3. Translation corpora (`bpcc`, `samanantar`) stay separated from conversational SFT unless explicitly ablated.
4. Machine-translated content is never labeled human-verified.
5. Private user-uploaded datasets remain isolated and are never merged into shared training without explicit opt-in.
