"""Append-only, hash-chained audit log and review records.

entry_hash = sha256(prev_hash + "|" + canonical_json(payload)).
The first entry uses prev_hash = 64 zeros. Verification recomputes the whole
chain and reports the first bad sequence number, if any.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.canonical import canonical_json
from app.storage.models import AuditEntry, Review

GENESIS_PREV_HASH = "0" * 64


def utc_now_iso() -> str:
    now = datetime.now(UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def compute_entry_hash(prev_hash: str, payload_json: str) -> str:
    return hashlib.sha256(f"{prev_hash}|{payload_json}".encode()).hexdigest()


@dataclass(frozen=True)
class VerifyResult:
    valid: bool
    count: int
    first_bad_seq: int | None = None


class ReviewNotFoundError(Exception):
    """No decision with this id exists."""


class ReviewConflictError(Exception):
    """The decision is not escalated, or it was already reviewed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class AuditLog:
    """Append-only ledger.

    A process-level lock serializes appends so two writers never chain onto the
    same previous hash. Multi-process deployments need a database-level lock
    (documented in ARCHITECTURE.md as out of scope for v1).
    """

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory
        self._lock = threading.Lock()

    def append(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        decision_id: str | None = None,
        verdict: str | None = None,
    ) -> AuditEntry:
        payload_json = canonical_json(payload)
        with self._lock:
            session = self._session_factory()
            try:
                with session.begin():
                    last = session.execute(
                        select(AuditEntry).order_by(AuditEntry.seq.desc()).limit(1)
                    ).scalar_one_or_none()
                    prev_hash = last.entry_hash if last is not None else GENESIS_PREV_HASH
                    entry = AuditEntry(
                        created_at=utc_now_iso(),
                        event_type=event_type,
                        prev_hash=prev_hash,
                        entry_hash=compute_entry_hash(prev_hash, payload_json),
                        payload_json=payload_json,
                        decision_id=decision_id,
                        verdict=verdict,
                    )
                    session.add(entry)
                    session.flush()
                return entry
            finally:
                session.close()

    def entries_after(self, after_seq: int, limit: int) -> list[AuditEntry]:
        with self._session_factory() as session:
            stmt = (
                select(AuditEntry)
                .where(AuditEntry.seq > after_seq)
                .order_by(AuditEntry.seq.asc())
                .limit(limit)
            )
            return list(session.execute(stmt).scalars().all())

    def count(self) -> int:
        with self._session_factory() as session:
            rows = session.execute(select(AuditEntry.seq)).scalars().all()
            return len(rows)

    def verify(self) -> VerifyResult:
        with self._session_factory() as session:
            rows = list(session.execute(select(AuditEntry).order_by(AuditEntry.seq.asc())).scalars().all())
        expected_seq = 1
        prev_hash = GENESIS_PREV_HASH
        for row in rows:
            if row.seq != expected_seq:
                return VerifyResult(valid=False, count=len(rows), first_bad_seq=expected_seq)
            if row.prev_hash != prev_hash:
                return VerifyResult(valid=False, count=len(rows), first_bad_seq=row.seq)
            if compute_entry_hash(row.prev_hash, row.payload_json) != row.entry_hash:
                return VerifyResult(valid=False, count=len(rows), first_bad_seq=row.seq)
            prev_hash = row.entry_hash
            expected_seq += 1
        return VerifyResult(valid=True, count=len(rows), first_bad_seq=None)

    def list_pending_reviews(self) -> list[AuditEntry]:
        with self._session_factory() as session:
            stmt = (
                select(AuditEntry)
                .outerjoin(Review, Review.decision_id == AuditEntry.decision_id)
                .where(
                    AuditEntry.event_type == "decision",
                    AuditEntry.verdict == "ESCALATE",
                    Review.decision_id.is_(None),
                )
                .order_by(AuditEntry.seq.asc())
            )
            return list(session.execute(stmt).scalars().all())

    def record_review(self, decision_id: str, outcome: str, reviewer: str, reason: str) -> Review:
        with self._lock:
            session = self._session_factory()
            try:
                decision = session.execute(
                    select(AuditEntry)
                    .where(AuditEntry.decision_id == decision_id, AuditEntry.event_type == "decision")
                    .limit(1)
                ).scalar_one_or_none()
                if decision is None:
                    raise ReviewNotFoundError(decision_id)
                if decision.verdict != "ESCALATE":
                    raise ReviewConflictError("not_escalated", "Decision is not an ESCALATE decision.")
                if session.get(Review, decision_id) is not None:
                    raise ReviewConflictError("already_reviewed", "Decision already has a review.")
                review = Review(
                    decision_id=decision_id,
                    outcome=outcome,
                    reviewer=reviewer,
                    reason=reason,
                    created_at=utc_now_iso(),
                )
                session.add(review)
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise ReviewConflictError("already_reviewed", "Decision already has a review.") from exc
            finally:
                session.close()
        self.append(
            "review",
            {
                "decision_id": decision_id,
                "outcome": outcome,
                "reviewer": reviewer,
                "reason": reason,
            },
        )
        return review
