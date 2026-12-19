"""Adapter boundary: decisions, question payloads, and the model protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class AdapterError(Exception):
    """The adapter failed to produce a decision (network, config, runtime)."""


@dataclass(frozen=True)
class ModelQuestion:
    """A server-side question passed to an adapter. Never built from request text."""

    id: str
    type: str  # "noul" (yes/no) for every gate question
    instructions: str
    criteria: dict[str, str] | None = None


@dataclass(frozen=True)
class Decision:
    """One model answer for one question."""

    label: bool
    probability: float  # P(question statement is true)
    confidence: float
    model_version: str


class DecisionModel(Protocol):
    """Anything that can score typed questions over a serialized state."""

    name: str
    hosted: bool
    model_version: str

    async def score(
        self, state_text: str, questions: dict[str, ModelQuestion]
    ) -> dict[str, Decision]: ...
