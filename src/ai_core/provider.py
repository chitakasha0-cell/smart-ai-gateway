"""Pluggable model providers supporting deterministic offline mode and OpenAI/Ollama HTTP APIs."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Protocol

from ai_core.models import (
    CompletionRequest,
    CompletionResponse,
    ModelTier,
    UsageStats,
)

MODEL_COST_PER_1K = {
    ModelTier.SLM.value: (0.00015, 0.0004),
    ModelTier.BALANCED.value: (0.0015, 0.006),
    ModelTier.REASONING.value: (0.005, 0.015),
}


class ModelProvider(Protocol):
    """Protocol implemented by local and HTTP model providers."""

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Execute a chat completion request."""
        ...


def estimate_tokens(text: str) -> int:
    """Estimate token count using a ~4 chars/token heuristic with word floor."""
    words = len(text.split())
    chars = max(1, len(text) // 4)
    return max(words, chars)


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD cost for a model tier."""
    in_rate, out_rate = MODEL_COST_PER_1K.get(model, (0.001, 0.003))
    return round((prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate, 6)


class LocalEngineProvider:
    """Deterministic zero-API-key inference engine for offline development and CI tests."""

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        t0 = time.perf_counter()
        prompt_text = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            request.messages[-1].content if request.messages else "",
        )
        lowered = last_user.lower()

        if "json" in lowered and ("schema" in lowered or "extract" in lowered):
            content = json.dumps(
                {
                    "summary": f"Structured synthesis for query: {last_user[:80]}",
                    "confidence": 0.92,
                    "tier": request.model,
                }
            )
        elif "context:" in lowered or "sources:" in lowered:
            lines = [ln.strip() for ln in last_user.splitlines() if ln.strip()]
            evidence = [ln for ln in lines if ln.startswith("[")][:3]
            joined = " | ".join(evidence) if evidence else last_user[:160]
            content = f"Grounded synthesis ({request.model}): {joined}"
        else:
            content = (
                f"[{request.model}] Processed request deterministically: "
                f"{last_user.strip()[:220]}"
            )

        p_tok = estimate_tokens(prompt_text)
        c_tok = min(request.max_tokens, estimate_tokens(content))
        latency_ms = round((time.perf_counter() - t0) * 1000.0 + 1.2, 3)

        return CompletionResponse(
            id=f"chatcmpl-local-{uuid.uuid4().hex[:10]}",
            model=request.model,
            content=content,
            usage=UsageStats(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                estimated_cost_usd=estimate_cost(request.model, p_tok, c_tok),
            ),
            latency_ms=latency_ms,
            provider="local-engine",
            cached=False,
        )


class OpenAICompatibleProvider:
    """HTTP client for OpenAI, OpenRouter, LiteLLM, vLLM, or local Ollama `/v1` endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "ollama",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        t0 = time.perf_counter()
        payload = {
            "model": request.model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        choice = data["choices"][0]["message"]["content"]
        usage_raw = data.get("usage", {})
        p_tok = int(usage_raw.get("prompt_tokens", 0))
        c_tok = int(usage_raw.get("completion_tokens", 0))
        t_tok = int(usage_raw.get("total_tokens", p_tok + c_tok))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return CompletionResponse(
            id=data.get("id", f"chatcmpl-http-{uuid.uuid4().hex[:10]}"),
            model=data.get("model", request.model),
            content=choice,
            usage=UsageStats(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                estimated_cost_usd=estimate_cost(request.model, p_tok, c_tok),
            ),
            latency_ms=latency_ms,
            provider=self.base_url,
            cached=False,
        )


def build_provider() -> ModelProvider:
    """Select an HTTP provider when env vars are set, otherwise LocalEngineProvider."""
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")
    if base_url:
        return OpenAICompatibleProvider(base_url=base_url, api_key=api_key or "ollama")
    if api_key:
        return OpenAICompatibleProvider(base_url="https://api.openai.com/v1", api_key=api_key)
    return LocalEngineProvider()
