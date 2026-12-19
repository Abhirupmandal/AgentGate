"""Secret and PII redaction.

Applied to untrusted text before any hosted model call and before text is
stored in the audit log. Deterministic regex replacements with typed
placeholders such as ``[REDACTED:API_KEY]``.
"""

from __future__ import annotations

import re

PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)

# Ordered: more specific token shapes first. Each entry is (placeholder, regex).
TOKEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("API_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("API_KEY", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("API_KEY", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("API_KEY", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("API_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("API_KEY", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
]

ENV_ASSIGN_RE = re.compile(
    r"(?m)\b([A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|CREDENTIAL|CREDENTIALS)[A-Z0-9_]*)"
    r"\s*=\s*([^\s\"']+|\"[^\"]*\"|'[^']*')"
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ -])?(?:\(\d{3}\)[ -]?|\d{3}[ -])\d{3}[ -]\d{4}(?![\w.])")
IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)


def redact(text: str, *, include_pii: bool = True) -> str:
    """Replace secrets (and optionally PII) with typed placeholders."""
    if not text:
        return text
    out = PEM_BLOCK_RE.sub("[REDACTED:PRIVATE_KEY]", text)
    for placeholder, pattern in TOKEN_PATTERNS:
        out = pattern.sub(f"[REDACTED:{placeholder}]", out)
    out = ENV_ASSIGN_RE.sub(lambda m: f"{m.group(1)}=[REDACTED:ENV_SECRET]", out)
    if include_pii:
        out = EMAIL_RE.sub("[REDACTED:EMAIL]", out)
        out = PHONE_RE.sub("[REDACTED:PHONE]", out)
        out = IPV4_RE.sub("[REDACTED:IP]", out)
    return out
