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
