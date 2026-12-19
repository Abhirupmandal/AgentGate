"""Policy read endpoint and audited threshold changes."""

from __future__ import annotations

import threading

from fastapi import APIRouter, HTTPException, Request

from app.api.auth import AdminDep, AuthDep
from app.api.schemas import PolicyOut, PolicyUpdateOut, ThresholdUpdateRequest
from app.core.audit import AuditLog
from app.core.config import Settings
from app.core.gate import Gate
from app.core.policy import Policy, PolicyError, UnknownQuestionError, update_thresholds

router = APIRouter()


@router.get("/v1/policy", response_model=PolicyOut)
async def get_policy(request: Request, _auth: AuthDep) -> PolicyOut:
    policy: Policy = request.app.state.policy
    return PolicyOut(
        policy_id=policy.policy_id,
        fail_mode=policy.fail_mode,
        timeout_ms=policy.timeout_ms,
        min_confidence=policy.min_confidence,
        thresholds=policy.thresholds,
        tools={name: list(spec.questions) for name, spec in policy.tools.items()},
    )


@router.post("/v1/policy/thresholds", response_model=PolicyUpdateOut)
async def set_thresholds(
    body: ThresholdUpdateRequest,
    request: Request,
    auth: AdminDep,
) -> PolicyUpdateOut:
    settings: Settings = request.app.state.settings
    gate: Gate = request.app.state.gate
    audit: AuditLog = request.app.state.audit
    lock: threading.Lock = request.app.state.policy_lock
    with lock:
        try:
            new_policy, record = update_thresholds(settings.policy_path, body.changes, body.reason)
        except UnknownQuestionError as exc:
            raise HTTPException(
                status_code=422, detail={"code": "unknown_question", "message": str(exc)}
            ) from exc
        except PolicyError as exc:
            raise HTTPException(
                status_code=422, detail={"code": "policy_error", "message": str(exc)}
            ) from exc
        request.app.state.policy = new_policy
        gate.set_policy(new_policy)
        audit.append("policy_change", {**record, "actor": auth.key_id})
    return PolicyUpdateOut(
        policy_id=new_policy.policy_id,
        previous_policy_id=str(record["previous_policy_id"]),
        thresholds=new_policy.thresholds,
        reason=str(record["reason"]),
    )
