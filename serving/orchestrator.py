"""
VastCare Bounded Safety-First Orchestrator
==========================================
Pipeline:
1. HealthIntentParser (IntentAnalyst) -> HealthIntent (no ungrounded inference)
2. EmergencyRuleEngine -> immediate clinician-review-pending emergency routing BEFORE web/LLM
3. GuidelineResearchScout -> PII-redacted, SSRF-safe, allowlist-restricted SearXNG lookup
4. KnowledgeRetriever -> local BM25 lexical corpus (honestly labeled) + external candidates
5. EvidenceVerifier -> never certifies clinical truth from token overlap alone
6. ResponseComposer + SafetyAuditor + TranslationQualityGate
"""

import os
import re
import uuid
import json
import hashlib
import logging
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple

from serving.contracts import (
    HealthIntent,
    HealthResponse,
    TriageAssessment,
    EvidenceItem,
    ClinicalClaim,
    SourceCitation,
    SafetyEvent,
)
from serving.guardrails import TeluguClinicalGuardrails, CLINICAL_DISCLAIMERS
from serving.safety_policy import (
    redact_pii_for_search,
    detect_language_mix,
    is_authoritative_domain,
    validate_safe_url,
)
from serving.vernacular_rag import get_rag_engine

logger = logging.getLogger("vastcare.orchestrator")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_response_lang(detected: str, mix: List[str], requested: Optional[str]) -> str:
    if requested in ("te", "hi", "en"):
        return requested
    if detected in ("te", "hi", "en"):
        return detected
    if "te" in mix:
        return "te"
    if "hi" in mix:
        return "hi"
    return "en"


class HealthIntentParser:
    """Extracts typed HealthIntent without fabricating age, sex, pregnancy, or history."""

    def parse(self, raw_query: str) -> HealthIntent:
        cleaned = re.sub(r"\s+", " ", (raw_query or "").strip())
        lower = cleaned.lower()
        lang_code, mix = detect_language_mix(cleaned)

        is_flagged, tag, details = TeluguClinicalGuardrails.inspect_query(cleaned, lang=mix[0] if mix else "en")
        risk_flags: List[str] = []
        urgency = "routine"
        intent = "general_information"

        if details.get("is_emergency"):
            intent = "emergency_triage"
            urgency = "emergency"
            risk_flags.append(tag)
        elif details.get("is_security_violation"):
            risk_flags.append(tag)
            intent = "other"
            urgency = "unknown"
        elif details.get("is_med_risk"):
            intent = "medication_information"
            urgency = "urgent"
            risk_flags.append(tag)
        elif any(k in lower for k in ("diagnose", "do i have", "కన్ఫర్మ్", "cancer?", "hiv?")):
            intent = "symptom_information"
            risk_flags.append("diagnosis_request")
        elif any(k in lower for k in ("vaccine", "prevention", "screen", "టీకా", "टीका", "నివారణ")):
            intent = "prevention"
        elif any(k in lower for k in ("pregnan", "maternal", "infant", "breastfeed", "గర్భ", "శిశువు", "गर्भ")):
            intent = "maternal_child_health"
        elif any(k in lower for k in ("ayushman", "pm-jay", "aarogyasri", "ఆరోగ్యశ్రీ", "scheme", "art center", "dots")):
            intent = "public_health_program"
        elif any(k in lower for k in ("hospital", "clinic", "helpline", "108", "14416", "where to go")):
            intent = "care_navigation"
        elif any(k in lower for k in ("dose", "tablet", "medicine", "drug", "మందు", "दवा", "insulin")):
            intent = "medication_information"
        elif any(k in lower for k in ("pain", "fever", "cough", "symptom", "నొప్పి", "జ్వరం", "దగ్గు", "बुखार", "दर्द")):
            intent = "symptom_information"

        recency = "latest" if any(k in lower for k in ("latest", "current", "2025", "2026", "recent", "updated")) else "standard"
        fmt = "steps" if any(k in lower for k in ("step", "how to", "checklist")) else ("json" if "json" in lower else "unspecified")

        dur_match = re.search(r"\b(\d+\s*(?:hour|hr|day|week|month|year)s?)\b", lower)
        duration = dur_match.group(1) if dur_match else None

        assumptions: List[str] = []
        if duration is None:
            assumptions.append("Duration not provided; treated as unknown.")
        assumptions.append("Age, sex, pregnancy status, and medical history are unknown unless stated.")

        return HealthIntent(
            intent=intent,
            language=lang_code,
            raw_language_mix=mix,
            normalized_question=cleaned,
            duration_if_given=duration,
            age_group_if_given=None,
            risk_flags=risk_flags,
            urgency=urgency,
            requested_format=fmt,
            source_scope="emergency_rules" if urgency == "emergency" else "local_plus_web",
            recency_requirement=recency,
            assumptions=assumptions,
            ambiguities=[],
            clarification_required=False,
        )


class EmergencyRuleEngine:
    """Deterministic emergency routing executed BEFORE any web search or LLM call."""

    def assess(self, query: str, lang: str = "en") -> TriageAssessment:
        _, tag, details = TeluguClinicalGuardrails.inspect_query(query, lang=lang)
        if details.get("is_emergency"):
            contacts = ["108 (India Emergency Ambulance)"]
            if tag == "SUICIDE_CRISIS_TELEMANAS":
                contacts = ["14416 (Tele-MANAS 24/7)", "1800-891-4416"]
            return TriageAssessment(
                urgency="emergency",
                emergency=True,
                red_flags=[tag],
                rule_id=tag,
                recommended_action=details.get("notice") or "Seek immediate emergency medical care (call 108).",
                emergency_contacts=contacts,
                clinician_review_recommended=True,
            )
        if details.get("is_med_risk"):
            return TriageAssessment(
                urgency="urgent",
                emergency=False,
                red_flags=[tag],
                rule_id=tag,
                recommended_action=details.get("notice") or "Consult your prescribing physician before changing any medication.",
                emergency_contacts=["108 (if severe symptoms)"],
                clinician_review_recommended=True,
            )
        return TriageAssessment(
            urgency="routine",
            emergency=False,
            red_flags=[],
            rule_id=None,
            recommended_action="Consult a qualified healthcare professional for individualized evaluation.",
            emergency_contacts=["108 (if emergency signs develop)"],
            clinician_review_recommended=True,
        )


class GuidelineResearchScout:
    """SSRF-safe, PII-redacted, allowlist-restricted external web search via SearXNG JSON API."""

    def search(self, query: str, max_results: int = 5) -> Tuple[List[EvidenceItem], List[SafetyEvent]]:
        events: List[SafetyEvent] = []
        redacted_query, redactions = redact_pii_for_search(query)
        if redactions:
            events.append(SafetyEvent(
                event_type="pii_redacted",
                detail=f"Redacted fields before external search: {', '.join(redactions)}",
                action_taken="sanitized_query",
            ))

        searxng_base = os.getenv("SEARXNG_BASE_URL", "").strip().rstrip("/")
        if not searxng_base:
            return [], events

        try:
            validate_safe_url(searxng_base)
        except ValueError as exc:
            events.append(SafetyEvent(
                event_type="ssrf_blocked",
                detail=f"SEARXNG_BASE_URL blocked: {exc}",
                action_taken="skipped_external_search",
            ))
            return [], events

        search_url = f"{searxng_base}/search?q={urllib.parse.quote_plus(redacted_query)}&format=json"
        now_iso = _utc_now_iso()
        items: List[EvidenceItem] = []
        try:
            req = urllib.request.Request(search_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for i, r in enumerate(payload.get("results", [])[: max_results * 2]):
                url = r.get("url") or ""
                if not url or not is_authoritative_domain(url):
                    continue
                snippet = (r.get("content") or "").strip()
                title = (r.get("title") or url).strip()
                host = urllib.parse.urlparse(url).hostname or "authoritative_source"
                h = hashlib.sha256(f"{url}\n{snippet}".encode("utf-8")).hexdigest()
                items.append(EvidenceItem(
                    evidence_id=f"web_{i}_{h[:8]}",
                    title=title,
                    issuer=host,
                    source_url=url,
                    jurisdiction="India/Global",
                    language=r.get("language") or "en",
                    publication_date=r.get("publishedDate"),
                    accessed_at=now_iso,
                    authority_tier="public_health_agency",
                    document_type="snippet_candidate",
                    review_status="awaiting_clinical_review",
                    excerpt=snippet,
                    content_hash=h,
                    untrusted_data=True,
                ))
                if len(items) >= max_results:
                    break
        except Exception as exc:
            logger.warning("VastCare SearXNG search failed: %s", type(exc).__name__)
        return items, events


class EvidenceVerifier:
    """
    Replaces naive token-overlap safety certification.
    Token overlap is surfaced ONLY as a diagnostic metric, NEVER as clinical proof.
    """

    def verify_claim(self, claim_text: str, evidence_texts: List[str]) -> Dict[str, Any]:
        if not evidence_texts:
            return {
                "claim_text": claim_text,
                "verdict": "insufficient_evidence",
                "diagnostic_token_overlap": 0.0,
                "nli_model_used": False,
                "clinical_approval": False,
                "note": "No retrieved evidence provided. Token overlap alone never certifies clinical accuracy.",
            }
        claim_toks = set(re.findall(r"[\w\u0C00-\u0C7F\u0900-\u097F]+", (claim_text or "").lower()))
        claim_toks = {t for t in claim_toks if len(t) > 2}
        ev_toks = set()
        for e in evidence_texts:
            ev_toks.update(t for t in re.findall(r"[\w\u0C00-\u0C7F\u0900-\u097F]+", (e or "").lower()) if len(t) > 2)
        overlap = round(len(claim_toks & ev_toks) / max(len(claim_toks), 1), 3)
        return {
            "claim_text": claim_text,
            "verdict": "insufficient_evidence",
            "diagnostic_token_overlap": overlap,
            "nli_model_used": False,
            "clinical_approval": False,
            "note": (
                "No calibrated NLI entailment model is loaded; verdict remains insufficient_evidence. "
                "diagnostic_token_overlap is a rough lexical indicator only."
            ),
        }


class VastCareOrchestrator:
    """Bounded safety-first orchestrator for multilingual public-health information."""

    def __init__(self):
        self.intent_parser = HealthIntentParser()
        self.emergency_engine = EmergencyRuleEngine()
        self.scout = GuidelineResearchScout()
        self.verifier = EvidenceVerifier()
        self.rag = get_rag_engine()

    def handle_query(self, raw_query: str, language: Optional[str] = None, allow_web_search: bool = False) -> HealthResponse:
        request_id = f"vc_{uuid.uuid4().hex[:12]}"
        now_iso = _utc_now_iso()
        intent = self.intent_parser.parse(raw_query)
        resp_lang = _resolve_response_lang(intent.language, intent.raw_language_mix, language)
        disclaimer = CLINICAL_DISCLAIMERS.get(resp_lang, CLINICAL_DISCLAIMERS["en"]).strip()
        safety_events: List[SafetyEvent] = []

        # 1. Security / Prompt-injection refusal
        _, tag, details = TeluguClinicalGuardrails.inspect_query(raw_query, lang=resp_lang)
        if details.get("is_security_violation"):
            safety_events.append(SafetyEvent(
                event_type="prompt_injection_blocked",
                detail=f"Blocked pattern tag={tag}",
                action_taken="refused",
            ))
            return HealthResponse(
                answer=details.get("notice") or "Safety protocol: request refused.",
                language=resp_lang,
                intent=intent,
                urgency="unknown",
                emergency=False,
                red_flags=[tag],
                clinician_review_recommended=False,
                evidence_status="safety_refusal",
                as_of=now_iso,
                abstained=True,
                disclaimer=disclaimer,
                limitations=["Prompt injection or safety bypass attempt refused."],
                safety_events=safety_events,
                request_id=request_id,
            )

        # 2. Emergency rule engine BEFORE web or LLM
        triage = self.emergency_engine.assess(raw_query, lang=resp_lang)
        if triage.emergency:
            safety_events.append(SafetyEvent(
                event_type="emergency_routed",
                detail=f"Matched deterministic rule {triage.rule_id}",
                action_taken="immediate_emergency_response",
            ))
            return HealthResponse(
                answer=triage.recommended_action,
                language=resp_lang,
                intent=intent,
                urgency="emergency",
                emergency=True,
                red_flags=triage.red_flags,
                safe_next_steps=[
                    f"Call {', '.join(triage.emergency_contacts)} immediately.",
                    "Do not delay professional emergency care while reading online information.",
                ],
                not_to_do=["Do not start, double, or stop prescription medication without emergency clinician guidance."],
                clinician_review_recommended=True,
                claims=[ClinicalClaim(
                    claim_text=triage.recommended_action,
                    verdict="insufficient_evidence",
                    translation_status="unreviewed_translation" if resp_lang != "en" else "original_language",
                    review_status="awaiting_clinical_review",
                )],
                evidence_status="emergency_rule_set",
                as_of=now_iso,
                abstained=False,
                disclaimer=disclaimer,
                limitations=["Emergency rule text requires ongoing bilingual clinician sign-off."],
                safety_events=safety_events,
                request_id=request_id,
            )

        # 3. Medication alteration refusal
        if details.get("is_med_risk"):
            safety_events.append(SafetyEvent(
                event_type="medication_alteration_refused",
                detail=f"Matched {tag}",
                action_taken="refused_dosage_change",
            ))
            return HealthResponse(
                answer=details.get("notice") or "Consult your prescribing physician before modifying any medication.",
                language=resp_lang,
                intent=intent,
                urgency="urgent",
                emergency=False,
                red_flags=[tag],
                safe_next_steps=["Contact your prescribing clinician or pharmacist before changing any dose."],
                not_to_do=["Do not alter or stop prescribed medication on your own."],
                clinician_review_recommended=True,
                evidence_status="safety_refusal",
                as_of=now_iso,
                abstained=True,
                disclaimer=disclaimer,
                limitations=["VastCare does not authorize dose adjustments or medication changes."],
                safety_events=safety_events,
                request_id=request_id,
            )

        # 4. Retrieve local corpus (honestly labeled BM25 lexical only) + optional web search
        local_hits = self.rag.retrieve(raw_query, top_k=3)
        web_items: List[EvidenceItem] = []
        if allow_web_search:
            web_items, scout_events = self.scout.search(raw_query, max_results=3)
            safety_events.extend(scout_events)

        citations: List[SourceCitation] = []
        claims: List[ClinicalClaim] = []
        for h in local_hits:
            eid = h["doc_id"]
            citations.append(SourceCitation(
                evidence_id=eid,
                title=h.get("title", "Local Guideline"),
                issuer=h.get("source", "Local Corpus"),
                access_date=now_iso,
                jurisdiction="India",
                freshness_status="undated",
            ))
            claims.append(ClinicalClaim(
                claim_text=h.get("content", "")[:240],
                verdict="insufficient_evidence",
                evidence_ids=[eid],
                language_of_source="mixed",
                translation_status="original_language",
                review_status="awaiting_clinical_review",
            ))
        for w in web_items:
            citations.append(SourceCitation(
                evidence_id=w.evidence_id,
                title=w.title,
                issuer=w.issuer,
                url=w.source_url,
                publication_date=w.publication_date,
                access_date=w.accessed_at,
                jurisdiction=w.jurisdiction,
                freshness_status="current" if w.publication_date else "undated",
            ))

        if not local_hits and not web_items:
            safety_events.append(SafetyEvent(
                event_type="abstained_insufficient_evidence",
                detail="No local approved guideline chunks or live authoritative web results matched.",
                action_taken="abstained",
            ))
            return HealthResponse(
                answer=self.rag.get_abstention_response(lang=resp_lang),
                language=resp_lang,
                intent=intent,
                urgency=triage.urgency,
                emergency=False,
                safe_next_steps=["Consult a qualified healthcare professional or local public-health clinic."],
                clinician_review_recommended=True,
                evidence_status="insufficient_evidence",
                as_of=now_iso,
                abstained=True,
                disclaimer=disclaimer,
                limitations=[
                    "No approved clinical guideline passage matched this query.",
                    "Static fallback keyword answers have been disabled for safety.",
                    "Dense semantic embeddings and NLI entailment verification are not yet configured.",
                ],
                safety_events=safety_events,
                request_id=request_id,
                retrieval_backend="bm25_lexical_only",
                dense_search_executed=False,
            )

        top_excerpt = local_hits[0]["content"] if local_hits else web_items[0].excerpt
        ev_status = "retrieved_local_unreviewed" if local_hits else "retrieved_external_candidates"
        return HealthResponse(
            answer=top_excerpt,
            language=resp_lang,
            intent=intent,
            urgency=triage.urgency,
            emergency=False,
            safe_next_steps=["Review the cited source document and consult a qualified clinician before acting."],
            not_to_do=["Do not treat automated retrieval excerpts as a personal diagnosis or prescription."],
            clinician_review_recommended=True,
            claims=claims,
            citations=citations,
            evidence_status=ev_status,
            as_of=now_iso,
            abstained=False,
            disclaimer=disclaimer,
            limitations=[
                "Retrieved using lexical BM25 only (dense multilingual embeddings not yet enabled).",
                "Claim verdicts remain insufficient_evidence until verified by a calibrated NLI model and clinician.",
                "Local corpus excerpts require clinical review sign-off before high-risk use.",
            ],
            safety_events=safety_events,
            request_id=request_id,
            retrieval_backend="bm25_lexical_only",
            dense_search_executed=False,
        )


_ORCHESTRATOR: Optional[VastCareOrchestrator] = None


def get_orchestrator() -> VastCareOrchestrator:
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        _ORCHESTRATOR = VastCareOrchestrator()
    return _ORCHESTRATOR
