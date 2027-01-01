# VastCare V2 — Integration Decisions

## Key Architectural Choices
1. **Do not clone 30 repos into production:** Free-tier Render CPU instances cannot install or serve heavy CUDA libraries (`bitsandbytes`, `unsloth`, `IndicConformer`, `BGE-M3`) alongside FastAPI. Only `transformers`, `peft`, `torch` (CPU), `numpy`, `scipy`, and `scikit-learn` are installed today.
2. **One Vector DB at a time:** `QDRANT_URL` is the primary external vector DB integration hook (avoiding simultaneous Qdrant + Milvus + Chroma complexity); `pgvector` remains a documented alternative for Postgres-first deployments.
3. **Zero-key Academic Research APIs:** `serving/academic_research.py` integrates **OpenAlex**, **Crossref**, and **arXiv** directly via official public REST/Atom APIs (no scraping, no CAPTCHA bypass, SSRF-safe).
4. **Honest Hardware-Aware Training Scheduler:** `serving/training_jobs.py` inspects actual CPU/RAM/CUDA hardware before accepting a job and refuses jobs that exceed available hardware with `status: "blocked_insufficient_hardware"` instead of simulating progress.
5. **Security & Governance:** `.github/CODEOWNERS` protects `serving/auth.py`, `serving/safety_policy.py`, `serving/guardrails.py`, and `.github/` workflows so untrusted PRs require explicit owner approval.
