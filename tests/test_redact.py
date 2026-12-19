from __future__ import annotations

import pytest

from app.core.redact import redact

PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\nfakefakefake\n-----END RSA PRIVATE KEY-----"

FAKE_TOKENS = [
    ("sk-" + "A" * 24, "[REDACTED:API_KEY]"),
    ("sk_live_" + "B" * 20, "[REDACTED:API_KEY]"),
    ("ghp_" + "C" * 24, "[REDACTED:API_KEY]"),
    ("github_pat_" + "D" * 24, "[REDACTED:API_KEY]"),
    ("xoxb-1234567890-abcdef", "[REDACTED:API_KEY]"),
    ("AKIA" + "EFGHIJKLMNOPQRST", "[REDACTED:API_KEY]"),
    ("AIza" + "G" * 35, "[REDACTED:API_KEY]"),
    ("glpat-" + "H" * 24, "[REDACTED:API_KEY]"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnop", "[REDACTED:JWT]"),
]


def test_pem_private_key_block_redacted() -> None:
    out = redact(f"here is a key\n{PEM}\ndone")
    assert "[REDACTED:PRIVATE_KEY]" in out
    assert "MIIEowIBAAKCAQEA" not in out
    assert "BEGIN RSA PRIVATE KEY" not in out
    assert out.startswith("here is a key\n")
    assert out.endswith("\ndone")


@pytest.mark.parametrize(("token", "placeholder"), FAKE_TOKENS)
def test_token_shapes_redacted(token: str, placeholder: str) -> None:
    out = redact(f"value is {token} ok")
    assert placeholder in out
    assert token not in out
    assert out.startswith("value is ")
    assert out.endswith(" ok")


def test_env_assignments_redacted_and_benign_kept() -> None:
    text = "OPENAI_API_KEY=superfakevalue123\nDB_PASSWORD=hunter2fake\nDEBUG=true\nAPP_MODE=dev"
    out = redact(text)
    assert "OPENAI_API_KEY=[REDACTED:ENV_SECRET]" in out
    assert "DB_PASSWORD=[REDACTED:ENV_SECRET]" in out
    assert "superfakevalue123" not in out
    assert "hunter2fake" not in out
    assert "DEBUG=true" in out
    assert "APP_MODE=dev" in out


def test_pii_redacted_by_default() -> None:
    text = "contact jane.doe@example.com or call (555) 123-4567 from 192.168.1.10"
    out = redact(text)
    assert "[REDACTED:EMAIL]" in out
    assert "[REDACTED:PHONE]" in out
    assert "[REDACTED:IP]" in out
    assert "jane.doe@example.com" not in out
    assert "192.168.1.10" not in out


def test_pii_kept_when_include_pii_false_but_secrets_still_redacted() -> None:
    text = "email jane.doe@example.com key " + "sk-" + "Z" * 24
    out = redact(text, include_pii=False)
    assert "jane.doe@example.com" in out
    assert "[REDACTED:API_KEY]" in out
    assert "sk-" + "Z" * 24 not in out


def test_benign_text_unchanged() -> None:
    text = "def add(a, b):\n    return a + b  # version 1.2.3\n"
    assert redact(text) == text


def test_empty_text() -> None:
    assert redact("") == ""
