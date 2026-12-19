"""FastAPI application factory.

Run with: uvicorn app.main:create_app --factory
"""

from __future__ import annotations

import threading

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from app import __version__
from app.adapters.base import DecisionModel
from app.adapters.factory import build_adapter
from app.api import routes_audit, routes_gate, routes_health, routes_policy, routes_review
from app.api.auth import ApiKeyStore
from app.api.rate_limit import SlidingWindowLimiter, parse_rate_limit
from app.core.audit import AuditLog
from app.core.config import Settings
from app.core.gate import Gate
from app.core.policy import load_policy
from app.storage.db import create_engine_for, init_db, make_session_factory


def _error_response(
    status_code: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers=headers,
    )


def create_app(settings: Settings | None = None, adapter: DecisionModel | None = None) -> FastAPI:
    """Build the app. Initialization is eager, so tests do not need a lifespan."""
    settings = settings or Settings()
    policy = load_policy(settings.policy_path)
    engine = create_engine_for(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)
    audit = AuditLog(session_factory)
    auth = ApiKeyStore.from_raw(settings.api_keys)
    limit, window = parse_rate_limit(settings.rate_limit)
    limiter = SlidingWindowLimiter(limit, window)
    chosen_adapter = adapter or build_adapter(settings)
    gate = Gate(
        policy=policy,
        adapter=chosen_adapter,
        audit=audit,
        max_retention=settings.max_retention,
        timeout_ms_override=settings.timeout_ms,
    )

    app = FastAPI(
        title="AgentGate",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.policy = policy
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.audit = audit
    app.state.auth = auth
    app.state.limiter = limiter
    app.state.gate = gate
    app.state.policy_lock = threading.Lock()

    @app.middleware("http")
    async def limit_request_body(request: Request, call_next: RequestResponseEndpoint) -> Response:
        limit_bytes: int = request.app.state.settings.max_body_bytes
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                declared_length = int(declared)
            except ValueError:
                return _error_response(400, "bad_content_length", "Content-Length is not a number.")
            if declared_length < 0:
                return _error_response(400, "bad_content_length", "Content-Length is negative.")
            if declared_length > limit_bytes:
                return _error_response(413, "payload_too_large", "Request body exceeds the size limit.")
        else:
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > limit_bytes:
                    return _error_response(413, "payload_too_large", "Request body exceeds the size limit.")
                chunks.append(chunk)
            request._body = b"".join(chunks)
        return await call_next(request)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict) and "code" in detail and "message" in detail:
            body = {"error": {"code": str(detail["code"]), "message": str(detail["message"])}}
        else:
            body = {"error": {"code": "http_error", "message": str(detail)}}
        return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = []
        for error in exc.errors()[:20]:
            loc = [str(part) for part in error.get("loc", ())]
            details.append(
                {
                    "loc": loc,
                    "msg": str(error.get("msg", "")),
                    "type": str(error.get("type", "")),
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": details,
                }
            },
        )

    app.include_router(routes_gate.router)
    app.include_router(routes_review.router)
    app.include_router(routes_audit.router)
    app.include_router(routes_policy.router)
    app.include_router(routes_health.router)
    return app
