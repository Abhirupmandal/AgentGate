"""Audit log read and verify endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Query, Request

from app.api.auth import AuthDep
from app.api.schemas import AuditEntryOut, AuditPage, VerifyOut
from app.core.audit import AuditLog

router = APIRouter()


@router.get("/v1/audit", response_model=AuditPage)
async def list_audit(
    request: Request,
    _auth: AuthDep,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
) -> AuditPage:
    audit: AuditLog = request.app.state.audit
    entries = [
        AuditEntryOut(
            seq=entry.seq,
            created_at=entry.created_at,
            event_type=entry.event_type,
            prev_hash=entry.prev_hash,
            entry_hash=entry.entry_hash,
            payload=json.loads(entry.payload_json),
            decision_id=entry.decision_id,
            verdict=entry.verdict,
        )
        for entry in audit.entries_after(after_seq, limit)
    ]
    next_after = entries[-1].seq if entries else after_seq
    return AuditPage(entries=entries, next_after_seq=next_after)


@router.get("/v1/audit/verify", response_model=VerifyOut)
async def verify_audit(request: Request, _auth: AuthDep) -> VerifyOut:
    audit: AuditLog = request.app.state.audit
    result = audit.verify()
    return VerifyOut(valid=result.valid, count=result.count, first_bad_seq=result.first_bad_seq)
