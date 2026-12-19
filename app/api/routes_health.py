"""GET /v1/health: liveness, active policy, and audit chain status. Needs a key."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app import __version__
from app.api.auth import AuthDep
from app.api.schemas import HealthOut
from app.core.audit import AuditLog
from app.core.gate import Gate
from app.core.policy import Policy

router = APIRouter()


@router.get("/v1/health", response_model=HealthOut)
async def health(request: Request, _auth: AuthDep) -> HealthOut:
    audit: AuditLog = request.app.state.audit
    policy: Policy = request.app.state.policy
    gate: Gate = request.app.state.gate
    verify = audit.verify()
    return HealthOut(
        status="ok" if verify.valid else "degraded",
        version=__version__,
        policy_id=policy.policy_id,
        adapter=gate.adapter.name,
        audit_chain_valid=verify.valid,
        audit_entries=verify.count,
    )
