"""POST /v1/gate: decide on one tool call."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Request

from app.api.auth import AuthDep
from app.api.schemas import GateRequest, GateResponse
from app.core.gate import Gate

router = APIRouter()


@router.post("/v1/gate", response_model=GateResponse)
async def gate_call(body: GateRequest, request: Request, _auth: AuthDep) -> GateResponse:
    gate: Gate = request.app.state.gate
    result = await gate.decide(
        tool=body.tool,
        args=body.args,
        user_task=body.user_task,
        context=[item.model_dump() for item in body.context],
        retention=body.retention,
        request_id=body.request_id,
    )
    return GateResponse.model_validate(asdict(result))
