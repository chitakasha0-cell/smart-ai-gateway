"""Shared Pydantic schemas for model invocations, usage accounting, and tracing."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ModelTier(str, Enum):
    """Logical routing tiers for inference optimization."""

    SLM = "slm-local-8b"
    BALANCED = "balanced-chat"
    REASONING = "frontier-reasoning"


class ChatMessage(BaseModel):
    """Standard role/content message representation."""

    role: str = Field(..., pattern="^(system|user|assistant|tool)$")
    content: str
    name: str | None = None


class UsageStats(BaseModel):
    """Token and estimated USD cost metrics for an inference call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class CompletionRequest(BaseModel):
    """Normalized inference request across local and OpenAI-compatible providers."""

    model: str = ModelTier.BALANCED.value
    messages: list[ChatMessage]
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompletionResponse(BaseModel):
    """Normalized inference response with provider telemetry."""

    id: str
    model: str
    content: str
    usage: UsageStats
    latency_ms: float = 0.0
    provider: str = "local-engine"
    cached: bool = False


class TraceSpan(BaseModel):
    """Structured observability span recorded per operation."""

    trace_id: str
    span_id: str
    component: str
    operation: str
    status: str = "ok"
    latency_ms: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
