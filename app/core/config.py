"""Runtime settings loaded from AGENTGATE_* environment variables or .env."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTGATE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_keys: str = ""
    adapter: Literal["mock", "local", "gemini"] = "local"
    policy_path: str = "policies/default.yaml"
    database_url: str = "sqlite:///./agentgate.db"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_body_bytes: int = Field(default=65536, ge=1024)
    rate_limit: str = "60/10"
    max_retention: Literal["hash_only", "redacted", "full"] = "redacted"
    timeout_ms: int | None = Field(default=None, gt=0, le=60000)
    seed: int = 1234
    gemini_model: str = "gemini-decision-2"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_model_dir: str = "artifacts/local"
