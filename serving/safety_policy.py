"""
VastCare Safety Policy: PII Redaction, SSRF Guard, Domain Allowlist & Language ID
================================================================================
Independent safety layer enforcing:
- Redacting personal identifiers before any external search query.
- Blocking non-public/SSRF URLs (file://, localhost, private/link-local/reserved IPs).
- Allowlisting authoritative public-health domains (MoHFW, ICMR, NCDC, NACO, NHM, WHO).
- Detecting Telugu / Hindi / English / mixed scripts accurately.
"""

import re
import socket
import ipaddress
import urllib.parse
from typing import Tuple, List, Dict

AUTHORITATIVE_HEALTH_DOMAINS = (
    "mohfw.gov.in",
    "icmr.gov.in",
    "ncdc.gov.in",
    "naco.gov.in",
    "nhm.gov.in",
    "who.int",
    "cdc.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "europepmc.org",
    "health.telangana.gov.in",
    "hmfw.ap.gov.in",
)

_PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_MRN_RE = re.compile(r"\b(?:patient\s*id|mrn|uhid|abha)[\s:#-]*[a-zA-Z0-9-]{4,}\b", re.IGNORECASE)


def redact_pii_for_search(text: str) -> Tuple[str, List[str]]:
    """Redacts phone numbers, emails, Aadhaar-like 12-digit IDs, and patient IDs before web search."""
    redactions: List[str] = []
    out = text or ""

    if _EMAIL_RE.search(out):
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
        redactions.append("email")
    if _PHONE_RE.search(out):
        out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
        redactions.append("phone")
    if _AADHAAR_RE.search(out):
        out = _AADHAAR_RE.sub("[REDACTED_ID]", out)
        redactions.append("numeric_id")
    if _MRN_RE.search(out):
        out = _MRN_RE.sub("[REDACTED_PATIENT_ID]", out)
        redactions.append("patient_id")

    return out.strip(), redactions


def detect_language_mix(text: str) -> Tuple[str, List[str]]:
    """Detects Telugu, Devanagari (Hindi), English, or mixed script usage."""
    t = text or ""
    has_te = bool(re.search(r"[\u0C00-\u0C7F]", t))
    has_hi = bool(re.search(r"[\u0900-\u097F]", t))
    has_en = bool(re.search(r"[a-zA-Z]{2,}", t))

    mix: List[str] = []
    if has_te:
        mix.append("te")
    if has_hi:
        mix.append("hi")
    if has_en:
        mix.append("en")

    if len(mix) > 1:
        return "mixed", mix
    if mix:
        return mix[0], mix
    return "en", ["en"]


def is_authoritative_domain(url: str) -> bool:
    """Checks whether URL hostname matches an allowlisted public-health authority domain."""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in AUTHORITATIVE_HEALTH_DOMAINS)


def validate_safe_url(raw_url: str, resolve_dns: bool = True) -> str:
    """Prevents SSRF by allowing only public http/https endpoints."""
    parsed = urllib.parse.urlparse((raw_url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme or 'none'}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL hostname is required")
    if hostname.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError("Loopback hostnames are blocked")

    def _check_ip(ip_obj: ipaddress._BaseAddress) -> None:
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Blocked non-public IP address: {ip_obj}")

    try:
        literal_ip = ipaddress.ip_address(hostname)
        _check_ip(literal_ip)
        return raw_url
    except ValueError as exc:
        if "Blocked non-public IP" in str(exc):
            raise

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise ValueError(f"DNS resolution failed for host: {hostname}") from exc
        for info in infos:
            _check_ip(ipaddress.ip_address(info[4][0]))

    return raw_url


def get_source_registry() -> List[Dict[str, str]]:
    """Returns the authoritative public-health domain allowlist with authority tiers."""
    return [
        {"domain": "mohfw.gov.in", "issuer": "MoHFW India", "tier": "official_guideline", "scope": "India"},
        {"domain": "icmr.gov.in", "issuer": "ICMR", "tier": "official_guideline", "scope": "India"},
        {"domain": "ncdc.gov.in", "issuer": "NCDC India", "tier": "public_health_agency", "scope": "India"},
        {"domain": "naco.gov.in", "issuer": "NACO India", "tier": "official_guideline", "scope": "India"},
        {"domain": "nhm.gov.in", "issuer": "National Health Mission", "tier": "public_health_agency", "scope": "India"},
        {"domain": "who.int", "issuer": "World Health Organization", "tier": "official_guideline", "scope": "Global"},
        {"domain": "pubmed.ncbi.nlm.nih.gov", "issuer": "PubMed / NCBI", "tier": "peer_reviewed", "scope": "Global"},
        {"domain": "europepmc.org", "issuer": "Europe PMC", "tier": "peer_reviewed", "scope": "Global"},
        {"domain": "health.telangana.gov.in", "issuer": "Telangana Health Dept", "tier": "public_health_agency", "scope": "Telangana"},
        {"domain": "hmfw.ap.gov.in", "issuer": "AP Health Dept", "tier": "public_health_agency", "scope": "Andhra Pradesh"},
    ]
