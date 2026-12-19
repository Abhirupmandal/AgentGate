from __future__ import annotations

import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
AGENT_KEY = "test-agent-key-0001"
ADMIN_KEY = "test-admin-key-0002"
AGENT_HEADERS = {"X-API-Key": AGENT_KEY}
ADMIN_HEADERS = {"X-API-Key": ADMIN_KEY}


@pytest.fixture
def policy_path(tmp_path: Path) -> Path:
    dst = tmp_path / "default.yaml"
    shutil.copyfile(ROOT / "policies" / "default.yaml", dst)
    return dst


def make_settings(tmp_path: Path, policy_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_keys": f"{AGENT_KEY}:agent,{ADMIN_KEY}:admin",
        "adapter": "mock",
        "policy_path": str(policy_path),
        "database_url": f"sqlite:///{(tmp_path / 'agentgate.db').as_posix()}",
        "rate_limit": "1000/10",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def app(tmp_path: Path, policy_path: Path) -> FastAPI:
    return create_app(make_settings(tmp_path, policy_path))


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
