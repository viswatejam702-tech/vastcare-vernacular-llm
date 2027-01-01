"""
VastCare Academic Research Connectors (OpenAlex • Crossref • arXiv)
===================================================================
Uses official public REST/Atom APIs (no scraping, no API keys required).
Never fabricates DOIs, authors, titles, or URLs.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List

logger = logging.getLogger("vastcare.academic_research")

_USER_AGENT = "VastCare-Research/2.0 (https://github.com/viswatejam702-tech/vastcare-vernacular-llm)"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def search_openalex(query: str, max_results: int = 3, timeout: int = 8) -> List[Dict[str, Any]]:
    url = f"https://api.openalex.org/works?search={urllib.parse.quote_plus(query)}&per-page={max(1, min(max_results, 10))}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: List[Dict[str, Any]] = []
    for w in data.get("results", []):
        out.append({
            "source_provider": "openalex",
            "source_type": "academic_index",
            "source_id": w.get("id"),
            "title": w.get("title") or "Untitled",
            "authors": [a.get("author", {}).get("display_name") for a in (w.get("authorships") or [])[:5] if a.get("author", {}).get("display_name")],
            "publication_date": w.get("publication_date"),
            "doi": w.get("doi"),
            "url": w.get("doi") or w.get("id"),
            "retrieved_at": _now_iso(),
        })
    return out


def search_crossref(query: str, max_results: int = 3, timeout: int = 8) -> List[Dict[str, Any]]:
    url = f"https://api.crossref.org/works?query={urllib.parse.quote_plus(query)}&rows={max(1, min(max_results, 10))}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: List[Dict[str, Any]] = []
    for item in (data.get("message") or {}).get("items", []):
        titles = item.get("title") or []
        authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in (item.get("author") or [])[:5]]
        doi = item.get("DOI")
        date_parts = ((item.get("issued") or {}).get("date-parts") or [[]])[0]
        pub_date = "-".join(str(p) for p in date_parts) if date_parts else None
        out.append({
            "source_provider": "crossref",
            "source_type": "peer_reviewed_or_metadata",
            "source_id": doi,
            "title": titles[0] if titles else "Untitled",
            "authors": [a for a in authors if a],
            "publication_date": pub_date,
            "doi": doi,
            "url": item.get("URL") or (f"https://doi.org/{doi}" if doi else None),
            "retrieved_at": _now_iso(),
        })
    return out


def search_arxiv(query: str, max_results: int = 3, timeout: int = 8) -> List[Dict[str, Any]]:
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote_plus(query)}"
        f"&start=0&max_results={max(1, min(max_results, 10))}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        aid = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip() or None
        authors = [a.findtext("atom:name", default="", namespaces=ns).strip() for a in entry.findall("atom:author", ns)]
        out.append({
            "source_provider": "arxiv",
            "source_type": "preprint",
            "source_id": aid,
            "title": title or "Untitled",
            "authors": [a for a in authors if a][:5],
            "publication_date": published,
            "doi": None,
            "abstract": summary[:400],
            "url": aid,
            "retrieved_at": _now_iso(),
        })
    return out


def run_academic_search(query: str, providers: List[str] | None = None, max_per_provider: int = 3) -> Dict[str, Any]:
    """Query selected public academic APIs with per-provider error isolation."""
    selected = providers or ["openalex", "arxiv", "crossref"]
    dispatch = {
        "openalex": search_openalex,
        "arxiv": search_arxiv,
        "crossref": search_crossref,
    }
    results: List[Dict[str, Any]] = []
    errors: Dict[str, str] = {}
    for name in selected:
        fn = dispatch.get(name)
        if not fn:
            continue
        try:
            results.extend(fn(query, max_results=max_per_provider))
        except Exception as exc:
            logger.warning("Academic search provider %s failed: %s", name, type(exc).__name__)
            errors[name] = type(exc).__name__
    return {
        "query": query,
        "providers_attempted": [p for p in selected if p in dispatch],
        "results": results,
        "errors": errors,
        "note": "Distinguish preprints (arXiv) from peer-reviewed/indexed metadata (OpenAlex/Crossref).",
    }
