"""
VASTCARE — Zero-Dependency Python SDK (`VastCare`).
Targets live FastAPI endpoints (`serving/app.py`): `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/health-qa`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx


class VastCareAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"VastCare HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class VastCare:
    def __init__(
        self,
        base_url: str = "https://vastcare-vernacular-llm.onrender.com",
        api_key: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._timeout = timeout_s

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with httpx.Client(timeout=self._timeout) as client:
            r = client.request(method, f"{self.base_url}{path}", headers=self._headers(), json=body)
            if r.status_code >= 400:
                raise VastCareAPIError(r.status_code, r.text[:300])
            return r.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def list_models(self) -> Dict[str, Any]:
        return self._request("GET", "/v1/models")

    def chat(self, messages: List[Dict[str, str]], *, model: str = "vastcare-qwen2.5-3b-telugu-qlora") -> Dict[str, Any]:
        return self._request("POST", "/v1/chat/completions", {"model": model, "messages": messages})

    def health_qa(self, query: str, *, language: str = "te") -> Dict[str, Any]:
        return self._request("POST", "/v1/health-qa", {"query": query, "language": language})
