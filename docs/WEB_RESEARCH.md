# VastCare Live Web Research Architecture

- **Metasearch:** Self-hosted SearXNG (`SEARXNG_BASE_URL`, JSON format enabled). Never scrapes Google SERPs directly or bypasses CAPTCHAs.
- **PII Redaction:** `serving/safety_policy.py::redact_pii_for_search()` strips emails, phone numbers, 12-digit IDs, and patient/MRN/ABHA IDs before any external query.
- **SSRF Protection:** `validate_safe_url()` allows only `http`/`https` public endpoints (blocks `file://`, `localhost`, loopback, private, link-local, multicast, and reserved IPs).
- **Authoritative Domain Allowlist:** Restricted to `mohfw.gov.in`, `icmr.gov.in`, `ncdc.gov.in`, `naco.gov.in`, `nhm.gov.in`, `who.int`, `cdc.gov`, `pubmed.ncbi.nlm.nih.gov`, `europepmc.org`, `health.telangana.gov.in`, and `hmfw.ap.gov.in`.
- **Untrusted Data Rule:** Retrieved web snippets carry `untrusted_data: true` and `document_type: "snippet_candidate"` — never treated as executable instructions or verified guidelines until reviewed.
- **Protected Ingestion:** `POST /api/v1/guidelines/ingest` requires `X-Admin-Token` matching `VASTCARE_ADMIN_TOKEN` (`hmac.compare_digest`).
