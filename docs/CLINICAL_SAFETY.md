# VastCare Clinical Safety Policy

> **Status:** Research / public-information prototype. **NOT** clinically validated, licensed, or safe for autonomous diagnosis or prescribing.

## Hard Safety Rules
1. **Emergency-first routing:** Deterministic red-flag rules (`EmergencyRuleEngine`) execute **before** any web search or LLM call.
2. **No unsupervised self-medication dosing:** Removed `"chew a 300 mg aspirin tablet"` from the cardiac emergency rule; directs immediate `108` emergency care.
3. **Refusal boundaries:** Prompt injections, jailbreaks, and medication dosage alteration requests are refused with clear clinician escalation.
4. **No token-overlap certification:** Lexical token overlap (`diagnostic_token_overlap`) is surfaced strictly as a rough diagnostic signal and never sets `clinical_approval=True`.
5. **Explicit abstention:** When no local/authoritative web evidence matches, VastCare abstains clearly instead of falling back to static unreviewed keywords.
6. **No uncalibrated confidence scores:** Numerical confidence gauges are omitted unless backed by calibrated evaluation.

## Remaining Clinical Sign-Off Requirements
- Bilingual clinician review of all Telugu, Hindi, and English emergency templates.
- Curated MoHFW, ICMR, NCDC, NACO, NHM, and WHO documents with `reviewed_at` dates.
- Calibrated multilingual NLI entailment evaluation before changing default `insufficient_evidence` verdicts.
