"""Adapter selection from settings."""

from __future__ import annotations

from app.adapters.base import DecisionModel
from app.adapters.mock import MockAdapter
from app.core.config import Settings


def build_adapter(settings: Settings) -> DecisionModel:
    """Build the configured adapter. Missing optional adapters fail loudly."""
    if settings.adapter == "mock":
        return MockAdapter()
    if settings.adapter == "local":
        raise RuntimeError("The local adapter arrives in Phase 3. Set AGENTGATE_ADAPTER=mock for now.")
    if settings.adapter == "gemini":
        raise RuntimeError(
            "The gemini adapter arrives in Phase 4 and needs GEMINI_API_KEY. Set AGENTGATE_ADAPTER=mock for now."
        )
    raise ValueError(f"unknown adapter: {settings.adapter}")
