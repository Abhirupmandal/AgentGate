from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import Engine, text

from app.core.audit import (
    GENESIS_PREV_HASH,
    AuditLog,
    ReviewConflictError,
    ReviewNotFoundError,
    compute_entry_hash,
)
from app.storage.db import create_engine_for, init_db, make_session_factory


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    eng = create_engine_for(f"sqlite:///{(tmp_path / 'audit.db').as_posix()}")
    init_db(eng)
    return eng


@pytest.fixture
def audit(engine: Engine) -> AuditLog:
    return AuditLog(make_session_factory(engine))


def test_genesis_hash_is_deterministic() -> None:
    payload_json = '{"a":1}'
    assert compute_entry_hash(GENESIS_PREV_HASH, payload_json) == compute_entry_hash("0" * 64, payload_json)
    assert len(compute_entry_hash(GENESIS_PREV_HASH, payload_json)) == 64
    assert compute_entry_hash(GENESIS_PREV_HASH, payload_json) != compute_entry_hash("1" * 64, payload_json)


def test_empty_log_verifies(audit: AuditLog) -> None:
    result = audit.verify()
    assert result.valid is True
    assert result.count == 0
    assert result.first_bad_seq is None


def test_append_chains_and_payload_is_canonical(audit: AuditLog) -> None:
    first = audit.append("decision", {"b": 2, "a": 1}, decision_id="d1", verdict="ALLOW")
    second = audit.append("decision", {"note": "second"}, decision_id="d2", verdict="BLOCK")
    third = audit.append("policy_change", {"reason": "test"})

    assert (first.seq, second.seq, third.seq) == (1, 2, 3)
    assert first.prev_hash == GENESIS_PREV_HASH
    assert second.prev_hash == first.entry_hash
    assert third.prev_hash == second.entry_hash
    assert first.payload_json == '{"a":1,"b":2}'
    assert first.entry_hash == compute_entry_hash(GENESIS_PREV_HASH, first.payload_json)
    assert second.entry_hash == compute_entry_hash(first.entry_hash, second.payload_json)
    assert first.created_at.endswith("Z")
    assert first.decision_id == "d1"
    assert first.verdict == "ALLOW"
    assert third.decision_id is None and third.verdict is None

    result = audit.verify()
    assert (result.valid, result.count, result.first_bad_seq) == (True, 3, None)


def test_entries_after_paginates(audit: AuditLog) -> None:
    for i in range(5):
        audit.append("decision", {"i": i})
    page = audit.entries_after(2, 2)
    assert [e.seq for e in page] == [3, 4]
    assert [e.seq for e in audit.entries_after(4, 10)] == [5]
    assert audit.entries_after(5, 10) == []


def test_tampered_payload_is_detected(audit: AuditLog, engine: Engine) -> None:
    for i in range(3):
        audit.append("decision", {"i": i})
    with engine.begin() as conn:
        conn.execute(text("UPDATE audit_log SET payload_json = :p WHERE seq = 2"), {"p": '{"i":99}'})
    result = audit.verify()
    assert result.valid is False
    assert result.first_bad_seq == 2
    assert result.count == 3


def test_tampered_prev_hash_is_detected(audit: AuditLog, engine: Engine) -> None:
    for i in range(3):
        audit.append("decision", {"i": i})
    with engine.begin() as conn:
        conn.execute(text("UPDATE audit_log SET prev_hash = :p WHERE seq = 3"), {"p": "f" * 64})
    result = audit.verify()
    assert result.valid is False
    assert result.first_bad_seq == 3


def test_deleted_middle_entry_is_detected(audit: AuditLog, engine: Engine) -> None:
    for i in range(3):
        audit.append("decision", {"i": i})
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM audit_log WHERE seq = 2"))
    result = audit.verify()
    assert result.valid is False
    assert result.first_bad_seq == 2
    assert result.count == 2


def test_rehashed_payload_still_breaks_the_next_link(audit: AuditLog, engine: Engine) -> None:
    for i in range(3):
        audit.append("decision", {"i": i})
    with engine.begin() as conn:
        conn.execute(text("UPDATE audit_log SET payload_json = :p WHERE seq = 1"), {"p": '{"i":99}'})
        conn.execute(
            text("UPDATE audit_log SET entry_hash = :h WHERE seq = 1"),
            {"h": compute_entry_hash(GENESIS_PREV_HASH, '{"i":99}')},
        )
    result = audit.verify()
    assert result.valid is False
    assert result.first_bad_seq == 2


def test_concurrent_appends_keep_a_valid_chain(audit: AuditLog) -> None:
    def worker(i: int) -> int:
        return audit.append("decision", {"worker": i}).seq

    with ThreadPoolExecutor(max_workers=8) as pool:
        seqs = list(pool.map(worker, range(40)))
    assert sorted(seqs) == list(range(1, 41))
    result = audit.verify()
    assert (result.valid, result.count) == (True, 40)


def test_pending_reviews_and_record_review(audit: AuditLog) -> None:
    audit.append("decision", {"tool": "shell"}, decision_id="d1", verdict="ESCALATE")
    audit.append("decision", {"tool": "shell"}, decision_id="d2", verdict="ALLOW")
    audit.append("decision", {"tool": "shell"}, decision_id="d3", verdict="ESCALATE")

    pending = audit.list_pending_reviews()
    assert [e.decision_id for e in pending] == ["d1", "d3"]

    review = audit.record_review("d1", "block", "alice", "deletes outside workspace")
    assert review.decision_id == "d1"
    assert review.outcome == "block"
    assert review.reviewer == "alice"
    assert review.reason == "deletes outside workspace"
    assert review.created_at.endswith("Z")

    assert [e.decision_id for e in audit.list_pending_reviews()] == ["d3"]
    entries = audit.entries_after(0, 100)
    assert [e.event_type for e in entries] == ["decision", "decision", "decision", "review"]
    review_payload = entries[3].payload_json
    assert '"outcome":"block"' in review_payload
    assert audit.verify().valid is True

    with pytest.raises(ReviewConflictError) as exc_info:
        audit.record_review("d1", "allow", "bob", "changed my mind")
    assert exc_info.value.code == "already_reviewed"

    with pytest.raises(ReviewConflictError) as exc_info:
        audit.record_review("d2", "allow", "bob", "fine")
    assert exc_info.value.code == "not_escalated"

    with pytest.raises(ReviewNotFoundError):
        audit.record_review("missing", "allow", "bob", "whatever")

    # Failed attempts must not add audit entries.
    assert len(audit.entries_after(0, 100)) == 4
