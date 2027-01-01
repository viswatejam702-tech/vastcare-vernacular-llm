"""
VastCare Independent Authentication & Authorization Service
===========================================================
PBKDF2-SHA256 + HMAC-SHA256 signed tokens + HttpOnly cookies + DPDP consent gate
+ optional Cloudflare Turnstile human verification.
Zero hardcoded credentials, zero shared secrets with other projects.
"""

import os
import json
import hmac
import time
import base64
import hashlib
import secrets
import tempfile
import logging
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Dict, Any, Optional, Tuple, List

from pydantic import BaseModel, Field

logger = logging.getLogger("vastcare.auth")

TERMS_VERSION = (os.getenv("VASTCARE_TERMS_VERSION") or "2027-01-01").strip()
SESSION_COOKIE_NAME = "vc_session"

_AUTH_SECRET = os.getenv("VASTCARE_AUTH_SECRET") or secrets.token_urlsafe(32)
_AUTH_SECRET_EPHEMERAL = not bool(os.getenv("VASTCARE_AUTH_SECRET"))
_DB_PATH = os.getenv("VASTCARE_USERS_DB_PATH") or os.path.join(
    tempfile.gettempdir(), "vastcare_users.json"
)
_USERS_MEM: Dict[str, Dict[str, Any]] = {}


class VastCareRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., min_length=5, max_length=128)
    password: str = Field(..., min_length=8, max_length=128)
    organization: Optional[str] = Field(default="Independent User", max_length=100)
    consent_accepted: bool = Field(default=False)
    turnstile_token: Optional[str] = Field(default="")


class VastCareLoginRequest(BaseModel):
    account: str = Field(..., min_length=3, max_length=128)
    password: str = Field(..., min_length=6, max_length=128)
    turnstile_token: Optional[str] = Field(default="")


def _load_users() -> Dict[str, Dict[str, Any]]:
    if _USERS_MEM:
        return _USERS_MEM
    if os.path.exists(_DB_PATH):
        try:
            with open(_DB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    _USERS_MEM.update(data)
        except (OSError, json.JSONDecodeError):
            pass
    return _USERS_MEM


def _save_users(users: Dict[str, Dict[str, Any]]) -> None:
    try:
        with open(_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2)
    except OSError:
        logger.warning("VastCare users path not writable; using in-memory store.")


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    _, computed = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed, expected_hash)


def _mint_token(subject: str, role: str, ttl_seconds: int = 86_400, provider: str = "password") -> str:
    payload = {
        "sub": subject,
        "role": role,
        "provider": provider,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
        "jti": secrets.token_hex(8),
    }
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    sig = hmac.new(_AUTH_SECRET.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"vc.{body}.{sig_b64}"


def verify_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token or not isinstance(token, str):
        return None
    parts = token.strip().split(".")
    if len(parts) != 3 or parts[0] != "vc":
        return None
    _, body, sig_b64 = parts
    expected_sig = hmac.new(_AUTH_SECRET.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
    if not hmac.compare_digest(sig_b64, expected_b64):
        return None
    try:
        padded = body + "=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if not payload.get("sub") or int(payload.get("exp", 0)) <= int(time.time()):
            return None
        return payload
    except (ValueError, json.JSONDecodeError, TypeError):
        return None


def get_session_from_request(request: Any) -> Optional[Dict[str, Any]]:
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        session = verify_token(auth_header[7:].strip())
        if session:
            return session
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_token(cookie_token)


def require_role(request: Any, allowed_roles: List[str]) -> Optional[Dict[str, Any]]:
    session = get_session_from_request(request)
    if not session:
        return None
    if session.get("role") not in allowed_roles:
        return None
    return session


def get_turnstile_config() -> Dict[str, Any]:
    site_key = (os.getenv("VASTCARE_TURNSTILE_SITE_KEY") or os.getenv("TURNSTILE_SITE_KEY") or "").strip()
    secret = (os.getenv("VASTCARE_TURNSTILE_SECRET_KEY") or os.getenv("TURNSTILE_SECRET_KEY") or "").strip()
    enabled = bool(site_key and secret)
    return {"turnstile_enabled": enabled, "turnstile_site_key": site_key if enabled else None}


def verify_turnstile_token(token: Optional[str], remote_ip: Optional[str] = None) -> Tuple[bool, str]:
    secret = (os.getenv("VASTCARE_TURNSTILE_SECRET_KEY") or os.getenv("TURNSTILE_SECRET_KEY") or "").strip()
    if not secret:
        return True, ""
    if not token or not token.strip():
        return False, "Human verification (Turnstile) token is required."
    try:
        form = {"secret": secret, "response": token.strip()}
        if remote_ip:
            form["remoteip"] = remote_ip
        data = urllib.parse.urlencode(form).encode("utf-8")
        req = urllib.request.Request(
            "https://challenges.cloudflare.com/turnstile/v0/siteverify",
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        if not result.get("success"):
            return False, "Turnstile verification failed. Please retry."
        return True, ""
    except Exception:
        return False, "Could not reach Turnstile verification service."


def register_user(req: VastCareRegisterRequest) -> Dict[str, Any]:
    if req.consent_accepted is not True:
        raise ValueError("CONSENT_REQUIRED")
    email_key = req.email.strip().lower()
    users = _load_users()
    if email_key in users:
        raise ValueError("DUPLICATE_EMAIL")
    if any(u.get("username", "").lower() == req.username.strip().lower() for u in users.values()):
        raise ValueError("DUPLICATE_USERNAME")
    now_iso = datetime.now(timezone.utc).isoformat()
    salt_hex, hash_hex = _hash_password(req.password)
    users[email_key] = {
        "username": req.username.strip(),
        "email": email_key,
        "organization": req.organization or "Independent User",
        "role": "public_health_user",
        "consent_accepted_at": now_iso,
        "terms_version": TERMS_VERSION,
        "salt": salt_hex,
        "password_hash": hash_hex,
        "created_at": now_iso,
    }
    _save_users(users)
    return {
        "status": "REGISTERED",
        "email": email_key,
        "username": req.username.strip(),
        "role": "public_health_user",
        "terms_version": TERMS_VERSION,
        "consent_accepted_at": now_iso,
        "token": _mint_token(email_key, "public_health_user", provider="password"),
    }


def authenticate_user(req: VastCareLoginRequest) -> Optional[Dict[str, Any]]:
    key = req.account.strip().lower()
    users = _load_users()
    rec = users.get(key)
    if not rec:
        for u in users.values():
            if u.get("username", "").lower() == key:
                rec = u
                break
    if not rec or not _verify_password(req.password, rec["salt"], rec["password_hash"]):
        return None
    return {
        "status": "AUTHENTICATED",
        "email": rec["email"],
        "username": rec["username"],
        "role": rec.get("role", "public_health_user"),
        "terms_version": rec.get("terms_version", TERMS_VERSION),
        "token": _mint_token(rec["email"], rec.get("role", "public_health_user"), provider="password"),
        "token_signing": "ephemeral" if _AUTH_SECRET_EPHEMERAL else "configured",
    }
