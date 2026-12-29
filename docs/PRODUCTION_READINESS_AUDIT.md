# VastCare Production Readiness Audit

**Repository:** `vastcare-vernacular-llm` (`VTR/vernacular-telugu-llm`)  
**Product boundary:** Standalone open-source multilingual public-health information assistant (Telugu / Hindi / English). Independent of VISHVION services and credentials.  
**Status:** Research / public-information prototype — **NOT clinically validated or approved for diagnosis/prescribing**.

---

## Confirmed Source-Backed Findings

| # | Severity | File / Symbol | Finding | Fix Plan |
|---|----------|---------------|---------|----------|
| 1 | **CRITICAL** | `serving/app.py` (`TRILINGUAL_KNOWLEDGE_BASE`) | Hard-coded static dictionary embeds unreviewed clinical claims and numbers (`"chew a 300 mg aspirin tablet"`, `"40-50% success rate"`, `"HbA1c < 7.0%"`, `"Rs. 500-1000"`) without issuing authority, revision date, or clinical sign-off. | Route `/api/v1/health/query` through bounded `VastCareOrchestrator` backed by approved corpus retrieval + explicit abstention when unverified. Never return unreviewed static dict as live clinical guidance. |
| 2 | **CRITICAL** | `serving/guardrails.py` (`EMERGENCY_PATTERNS` line 64) | Emergency message for chest pain instructs user to `"chew a 300 mg aspirin tablet"`. Unsupervised medication instructions inside static rules risk harm (allergy, bleeding, wrong indication). | Update emergency routing to direct immediate `108` emergency services / clinician care without unsupervised self-medication dosing. Add transliterated Telugu/Hindi/code-switched variants. |
| 3 | **HIGH** | `serving/vernacular_rag.py` (`verify_claim_grounding`) | Uses simple lexical token-overlap ratio (`>= 0.20`) as a grounding verdict (`is_grounded`). Token overlap cannot verify clinical entailment or detect contradictions/negations. | Mark token overlap strictly as a rough diagnostic signal, NEVER a safety verdict. Default claim `verdict` to `insufficient_evidence` unless verified by source-policy + evidence passage match. |
| 4 | **HIGH** | `serving/vernacular_rag.py` (`retrieve`) | Claims "Dense Vector Term Frequency" but executes lexical BM25 + substring matching only. No Qdrant/dense embedding metadata or fallback disclosure. | Label retrieval honestly (`bm25_lexical_only`, `dense_search_executed: false`) and merge via RRF when a real dense embedding provider is configured. |
| 5 | **HIGH** | `serving/app.py` (`CORSMiddleware` line 45) | Permissive `allow_origins=["*"]` with no rate limiting or admin auth gate on ingestion endpoints. | Restrict CORS via `CORS_ALLOWED_ORIGINS` env var; require `VASTCARE_ADMIN_TOKEN` (verified via `hmac.compare_digest`) for `POST /api/v1/guidelines/ingest`. |
| 6 | **MEDIUM** | Missing contracts & PII redaction | No `HealthIntent` / `HealthResponse` Pydantic v2 contracts, no PII redaction before external web search, and no SSRF-protected authoritative-domain search layer. | Implement `serving/contracts.py`, `serving/safety_policy.py` (PII redaction + SSRF + authoritative allowlist), and `serving/orchestrator.py`. |

## Preserved Assets
- Untracked `experiments/cpu_study/primary_lora/` directory preserved untouched.
- Existing `data/rag_docs/`, `training/`, `eval/`, and `export/` pipelines left intact.
- Existing `/health` and `/health/live` endpoints preserved.

## Remaining Clinical Review Requirements
- Bilingual clinician review of all Telugu/Hindi/English emergency rules and medical disclaimers.
- Curated, versioned MoHFW/ICMR/NCDC/NACO/WHO guideline corpus signed off by qualified medical reviewers with `reviewed_at` dates.
- Real multilingual dense embedding benchmark (e.g., BGE-M3 / multilingual E5) and calibrated NLI entailment evaluation before claiming semantic verification.
