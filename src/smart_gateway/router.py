"""Complexity-aware model router and semantic similarity cache."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from pydantic import BaseModel

from ai_core.embeddings import cosine_similarity, embed_text
from ai_core.models import ChatMessage, CompletionResponse, ModelTier
from ai_core.provider import estimate_tokens

_COMPLEX_RE = re.compile(
    r"\b(?:architect|architecture|distributed|tradeoff|refactor|debug|proof|theorem|"
    r"multi-step|security|audit|kubernetes|consensus|race condition|optimize)\b",
    re.IGNORECASE,
)


class RoutingDecision(BaseModel):
    """Explains which model tier was chosen and why."""

    selected_model: str
    complexity_score: float
    reason: str


class ComplexityRouter:
    """Routes prompts across SLM, Balanced, and Frontier Reasoning tiers."""

    def select_model(self, requested_model: str, messages: list[ChatMessage]) -> RoutingDecision:
        if requested_model and requested_model != "auto":
            return RoutingDecision(
                selected_model=requested_model,
                complexity_score=0.5,
                reason="caller_pinned_model",
            )

        text = "\n".join(m.content for m in messages)
        tokens = estimate_tokens(text)
        has_code = "```" in text or "def " in text or "class " in text
        complex_hits = len(_COMPLEX_RE.findall(text))

        score = min(
            1.0,
            (tokens / 220.0) * 0.4 + (0.3 if has_code else 0.0) + min(0.45, complex_hits * 0.16),
        )
        score = round(score, 3)

        if score < 0.28:
            return RoutingDecision(
                selected_model=ModelTier.SLM.value,
                complexity_score=score,
                reason="low_complexity_slm_offload",
            )
        if score < 0.62:
            return RoutingDecision(
                selected_model=ModelTier.BALANCED.value,
                complexity_score=score,
                reason="medium_complexity_balanced",
            )
        return RoutingDecision(
            selected_model=ModelTier.REASONING.value,
            complexity_score=score,
            reason="high_complexity_reasoning",
        )


@dataclass
class _CacheEntry:
    model: str
    embedding: list[float]
    response: CompletionResponse
    expires_at: float


class SemanticCache:
    """In-memory embedding similarity cache with TTL expiration."""

    def __init__(self, similarity_threshold: float = 0.88, ttl_seconds: float = 3600.0) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self._entries: list[_CacheEntry] = []

    def lookup(self, model: str, messages: list[ChatMessage]) -> CompletionResponse | None:
        now = time.monotonic()
        self._entries = [e for e in self._entries if e.expires_at > now]
        query_text = "\n".join(f"{m.role}:{m.content.strip()}" for m in messages)
        q_vec = embed_text(query_text)

        best_score = -1.0
        best_entry: _CacheEntry | None = None
        for entry in self._entries:
            if entry.model != model:
                continue
            sim = cosine_similarity(q_vec, entry.embedding)
            if sim >= self.similarity_threshold and sim > best_score:
                best_score = sim
                best_entry = entry

        if best_entry is None:
            return None
        cached_resp = best_entry.response.model_copy(deep=True)
        cached_resp.cached = True
        cached_resp.latency_ms = 0.4
        cached_resp.usage.estimated_cost_usd = 0.0
        return cached_resp

    def store(self, model: str, messages: list[ChatMessage], response: CompletionResponse) -> None:
        query_text = "\n".join(f"{m.role}:{m.content.strip()}" for m in messages)
        self._entries.append(
            _CacheEntry(
                model=model,
                embedding=embed_text(query_text),
                response=response.model_copy(deep=True),
                expires_at=time.monotonic() + self.ttl_seconds,
            )
        )
