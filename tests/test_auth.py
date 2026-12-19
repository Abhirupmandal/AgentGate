from __future__ import annotations

import pytest
from starlette.requests import Request

from app.api.auth import ApiKeyStore, extract_key


def _request(headers: dict[str, str]) -> Request:
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    scope = {"type": "http", "method": "GET", "path": "/", "headers": raw_headers}
    return Request(scope)


def test_parse_roles_and_defaults() -> None:
    store = ApiKeyStore.from_raw("agent-key-0001:admin,plain-key-0002, another-key-0003:agent ")
    admin = store.verify("agent-key-0001")
    assert admin is not None
    assert admin.role == "admin"
    assert len(admin.key_id) == 12
    plain = store.verify("plain-key-0002")
    assert plain is not None
    assert plain.role == "agent"
    agent = store.verify("another-key-0003")
    assert agent is not None
    assert agent.role == "agent"


def test_colon_that_is_not_a_role_stays_in_key() -> None:
    store = ApiKeyStore.from_raw("abc:def")
    context = store.verify("abc:def")
    assert context is not None
    assert context.role == "agent"
    assert store.verify("abc") is None


def test_verify_rejects_wrong_and_empty_keys() -> None:
    store = ApiKeyStore.from_raw("good-key-0001:agent")
    assert store.verify("wrong-key-0002") is None
    assert store.verify(None) is None
    assert store.verify("") is None


def test_key_id_is_not_the_raw_key() -> None:
    store = ApiKeyStore.from_raw("secret-looking-key-0001:admin")
    context = store.verify("secret-looking-key-0001")
    assert context is not None
    assert "secret-looking-key" not in context.key_id


def test_duplicate_keys_are_ignored() -> None:
    store = ApiKeyStore.from_raw("same-key-0001:admin,same-key-0001:agent")
    context = store.verify("same-key-0001")
    assert context is not None
    assert context.role == "admin"


@pytest.mark.parametrize("raw", ["", "   ", ",,,", "  ,  "])
def test_empty_key_list_raises(raw: str) -> None:
    with pytest.raises(ValueError, match="at least one key"):
        ApiKeyStore.from_raw(raw)


def test_extract_key_from_headers() -> None:
    assert extract_key(_request({"X-API-Key": "k1"})) == "k1"
    assert extract_key(_request({"Authorization": "Bearer k2"})) == "k2"
    assert extract_key(_request({"Authorization": "bearer   k3  "})) == "k3"
    assert extract_key(_request({})) is None
    assert extract_key(_request({"Authorization": "Basic abc"})) is None
    assert extract_key(_request({"X-API-Key": "   "})) is None
