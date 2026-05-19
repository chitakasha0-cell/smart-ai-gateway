"""Complexity-aware model router and semantic similarity cache."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from pydantic import BaseModel

from ai_core.embeddings import cosine_similarity, embed_text
from ai_core.models import ChatMessage, CompletionResponse, ModelTier
from ai_core.provider import estimate_tokens
