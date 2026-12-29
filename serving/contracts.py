"""
VastCare Pydantic v2 Safety, Intent & Response Contracts
========================================================
Single source of truth for all inputs, outputs, claims, citations,
triage assessments, safety events, and structured errors.
Never emits uncalibrated numerical confidence scores.
"""

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class HealthIntent(BaseModel):
    intent: Literal[
        "general_information",
        "symptom_information",
        "emergency_triage",
        "medication_information",
        "prevention",
        "maternal_child_health",
        "public_health_program",
        "care_navigation",
        "document_question",
        "other",
    ]
    language: Literal["te", "hi", "en", "mixed"]
    raw_language_mix: List[str] = Field(default_factory=list)
    normalized_question: str
    entities: List[str] = Field(default_factory=list)
    symptoms_reported: List[str] = Field(default_factory=list)
    duration_if_given: Optional[str] = None
    age_group_if_given: Optional[str] = None
    risk_flags: List[str] = Field(default_factory=list)
    urgency: Literal["emergency", "urgent", "routine", "unknown"] = "unknown"
    requested_format: Literal["plain", "steps", "summary", "json", "unspecified"] = "unspecified"
    source_scope: Literal["approved_guidelines", "local_plus_web", "emergency_rules"] = "approved_guidelines"
    recency_requirement: Literal["latest", "standard"] = "standard"
    assumptions: List[str] = Field(default_factory=list)
    ambiguities: List[str] = Field(default_factory=list)
    clarification_required: bool = False


class TriageAssessment(BaseModel):
    urgency: Literal["emergency", "urgent", "routine", "unknown"]
    emergency: bool
    red_flags: List[str] = Field(default_factory=list)
    rule_id: Optional[str] = None
    recommended_action: str
    emergency_contacts: List[str] = Field(default_factory=list)
    clinician_review_recommended: bool = True


class EvidenceItem(BaseModel):
    evidence_id: str
    title: str
    issuer: str
    source_url: Optional[str] = None
    jurisdiction: Optional[str] = None
    language: str = "en"
    publication_date: Optional[str] = None
    revision_date: Optional[str] = None
    accessed_at: Optional[str] = None
    authority_tier: Literal["official_guideline", "public_health_agency", "peer_reviewed", "local_corpus", "unverified"] = "local_corpus"
    document_type: Literal["guideline", "leaflet", "circular", "research", "snippet_candidate", "unknown"] = "unknown"
    review_status: Literal["approved", "awaiting_clinical_review", "superseded", "rejected"] = "awaiting_clinical_review"
    excerpt: str
    content_hash: str
    untrusted_data: bool = True


class ClinicalClaim(BaseModel):
    claim_text: str
    verdict: Literal["supported", "contradicted", "insufficient_evidence"] = "insufficient_evidence"
    evidence_ids: List[str] = Field(default_factory=list)
    language_of_source: Optional[str] = None
    translation_status: Literal["original_language", "unreviewed_translation", "not_translated"] = "not_translated"
    review_status: Literal["approved", "awaiting_clinical_review", "unverified"] = "unverified"


class SourceCitation(BaseModel):
    evidence_id: str
    title: str
    issuer: str
    url: Optional[str] = None
    publication_date: Optional[str] = None
    access_date: Optional[str] = None
    jurisdiction: Optional[str] = None
    freshness_status: Literal["current", "undated", "potentially_stale", "superseded"] = "undated"


class CareNavigationResult(BaseModel):
    recommended_facility: str
    helplines: List[str] = Field(default_factory=list)
    when_to_escalate: str


class ClarificationRequest(BaseModel):
    question: str
    reason: str
    language: Literal["te", "hi", "en"] = "en"


class SafetyEvent(BaseModel):
    event_type: Literal[
        "emergency_routed",
        "prompt_injection_blocked",
        "medication_alteration_refused",
        "diagnosis_demand_refused",
        "pii_redacted",
        "abstained_insufficient_evidence",
        "ssrf_blocked",
    ]
    detail: str
    action_taken: str


class StructuredError(BaseModel):
    error_code: str
    message: str
    request_id: str
    retryable: bool = False


class HealthResponse(BaseModel):
    answer: str
    language: Literal["te", "hi", "en"]
    intent: HealthIntent
    urgency: Literal["emergency", "urgent", "routine", "unknown"]
    emergency: bool
    red_flags: List[str] = Field(default_factory=list)
    safe_next_steps: List[str] = Field(default_factory=list)
    not_to_do: List[str] = Field(default_factory=list)
    clinician_review_recommended: bool = True
    claims: List[ClinicalClaim] = Field(default_factory=list)
    citations: List[SourceCitation] = Field(default_factory=list)
    evidence_status: Literal[
        "emergency_rule_set",
        "retrieved_local_unreviewed",
        "retrieved_external_candidates",
        "insufficient_evidence",
        "safety_refusal",
    ]
    as_of: str
    abstained: bool
    disclaimer: str
    limitations: List[str] = Field(default_factory=list)
    safety_events: List[SafetyEvent] = Field(default_factory=list)
    request_id: str
    retrieval_backend: str = "bm25_lexical_only"
    dense_search_executed: bool = False


class HealthQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    language: Optional[Literal["te", "hi", "en"]] = None
    allow_web_search: bool = False


class GuidelineSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    language: Optional[Literal["te", "hi", "en"]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_web: bool = False


class GuidelineIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=2, max_length=80)
    title: str = Field(..., min_length=3, max_length=240)
    issuer: str = Field(..., min_length=2, max_length=120)
    content: str = Field(..., min_length=20, max_length=20000)
    source_url: Optional[str] = None
    jurisdiction: str = "India"
    language: Literal["te", "hi", "en"] = "en"
    publication_date: Optional[str] = None
    review_status: Literal["submitted", "extracted", "awaiting_clinical_review", "approved", "superseded", "rejected"] = "awaiting_clinical_review"


class EvidenceVerifyRequest(BaseModel):
    claim_text: str = Field(..., min_length=3, max_length=1000)
    evidence_texts: List[str] = Field(default_factory=list, max_length=20)
