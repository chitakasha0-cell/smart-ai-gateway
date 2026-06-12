"""CLI demo for Project 03: Smart AI Gateway."""

from __future__ import annotations

import argparse
import json

from ai_core.models import ChatMessage, CompletionRequest
from smart_gateway.gateway import SmartGateway


def run_demo() -> dict[str, object]:
    gw = SmartGateway()
    prompts = [
        "What does MCP stand for?",
        "what does mcp stand for",  # Semantic cache hit on normalized paraphrase
        (
            "Architect a distributed multi-step agent control plane with circuit breaker failover, "
            "```python\nasync def route(): pass\n``` and audit race conditions."
        ),
    ]
