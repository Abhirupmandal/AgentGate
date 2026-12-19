"""API key authentication with constant-time comparison and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from app.api.rate_limit import SlidingWindowLimiter

ALLOWED_ROLES = frozenset({"agent", "admin"})


@dataclass(frozen=True)
class AuthContext:
    key_id: str  # short hash prefix, never the raw key
    role: str


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


class ApiKeyStore:
    """Holds key digests only. Verification compares digests in constant time."""

    def __init__(self, entries: list[tuple[bytes, str, str]]) -> None:
        self._entries = entries

    @classmethod
    def from_raw(cls, raw: str) -> ApiKeyStore:
        entries: list[tuple[bytes, str, str]] = []
        seen: set[bytes] = set()
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            key = item
            role = "agent"
            if ":" in item:
                head, tail = item.rsplit(":", 1)
                if head and tail in ALLOWED_ROLES:
                    key, role = head, tail
            if not key:
                raise ValueError("AGENTGATE_API_KEYS contains an empty key")
            digest = _digest(key)
            if digest in seen:
                continue
            seen.add(digest)
            key_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
            entries.append((digest, key_id, role))
        if not entries:
            raise ValueError("AGENTGATE_API_KEYS must contain at least one key")
        return cls(entries)

    def verify(self, key: str | None) -> AuthContext | None:
        if not key:
            return None
        digest = _digest(key)
        match: AuthContext | None = None
        for expected, key_id, role in self._entries:
            # Compare every entry; do not return early.
            if hmac.compare_digest(digest, expected) and match is None:
                match = AuthContext(key_id=key_id, role=role)
        return match


def extract_key(request: Request) -> str | None:
    key = request.headers.get("x-api-key")
    if key is not None and key.strip():
        return key.strip()
    authorization = request.headers.get("authorization")
    if authorization is not None and authorization[:7].lower() == "bearer ":
        token = authorization[7:].strip()
        return token or None
    return None


def get_auth(request: Request) -> AuthContext:
    store: ApiKeyStore = request.app.state.auth
    context = store.verify(extract_key(request))
    if context is None:
        raise HTTPException(
            status_code=401,
            detail={"code": "unauthorized", "message": "Missing or invalid API key."},
            headers={"WWW-Authenticate": "ApiKey"},
        )
    limiter: SlidingWindowLimiter = request.app.state.limiter
    allowed, retry_after = limiter.allow(context.key_id)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail={"code": "rate_limited", "message": "Too many requests."},
            headers={"Retry-After": str(retry_after)},
        )
    return context


AuthDep = Annotated[AuthContext, Depends(get_auth)]


def require_admin(context: AuthDep) -> AuthContext:
    if context.role != "admin":
        raise HTTPException(
            status_code=403,
            detail={"code": "forbidden", "message": "This endpoint needs an admin key."},
        )
    return context


AdminDep = Annotated[AuthContext, Depends(require_admin)]
