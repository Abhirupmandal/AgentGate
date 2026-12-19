"""Review queue endpoints for escalated decisions."""

from __future__ import annotations

import json
from typing import Annotated, Literal, cast

from fastapi import APIRouter, HTTPException, Path, Request

from app.api.auth import AdminDep, AuthDep
from app.api.schemas import ReviewItem, ReviewOutcome, ReviewRequest
from app.core.audit import AuditLog, ReviewConflictError, ReviewNotFoundError

router = APIRouter()


@router.get("/v1/review", response_model=list[ReviewItem])
async def list_reviews(request: Request, _auth: AuthDep) -> list[ReviewItem]:
    audit: AuditLog = request.app.state.audit
    items: list[ReviewItem] = []
    for entry in audit.list_pending_reviews():
        payload = json.loads(entry.payload_json)
        items.append(
            ReviewItem(
                decision_id=entry.decision_id or "",
                seq=entry.seq,
                created_at=entry.created_at,
                tool=str(payload.get("tool", "")),
                state_hash=str(payload.get("state_hash", "")),
                policy_id=str(payload.get("policy_id", "")),
                model_version=str(payload.get("model_version", "")),
                retention=payload.get("retention"),
                state_retained=payload.get("state_retained"),
                questions=list(payload.get("questions", [])),
            )
        )
    return items


@router.post("/v1/review/{decision_id}", response_model=ReviewOutcome)
async def submit_review(
    body: ReviewRequest,
    request: Request,
    decision_id: Annotated[str, Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9-]+$")],
    _auth: AdminDep,
) -> ReviewOutcome:
    audit: AuditLog = request.app.state.audit
    try:
        review = audit.record_review(decision_id, body.outcome, body.reviewer, body.reason)
    except ReviewNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail={"code": "not_found", "message": "No decision with this id."}
        ) from exc
    except ReviewConflictError as exc:
        raise HTTPException(
            status_code=409, detail={"code": exc.code, "message": exc.message}
        ) from exc
    return ReviewOutcome(
        decision_id=review.decision_id,
        outcome=cast(Literal["allow", "block"], review.outcome),
        reviewer=review.reviewer,
        reason=review.reason,
        created_at=review.created_at,
    )
