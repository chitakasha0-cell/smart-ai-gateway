"""Shared runtime abstractions for the 2025-2026 AI Engineering Portfolio."""

from ai_core.embeddings import BM25Index, cosine_similarity, embed_text
from ai_core.models import (
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    ModelTier,
    TraceSpan,
    UsageStats,
)
from ai_core.provider import (
    LocalEngineProvider,
    ModelProvider,
    OpenAICompatibleProvider,
    build_provider,
)
from ai_core.telemetry import TraceStore, invoke_asgi, redact_sensitive

__all__ = [
    "BM25Index",
    "ChatMessage",
    "CompletionRequest",
    "CompletionResponse",
    "LocalEngineProvider",
    "ModelProvider",
    "ModelTier",
    "OpenAICompatibleProvider",
    "TraceSpan",
    "TraceStore",
    "UsageStats",
    "build_provider",
    "cosine_similarity",
    "embed_text",
    "invoke_asgi",
    "redact_sensitive",
]
