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
    results = []
    for text in prompts:
        resp, dec = gw.chat_completions(
            CompletionRequest(model="auto", messages=[ChatMessage(role="user", content=text)]),
            team_id="platform-ai",
        )
        results.append(
            {
                "prompt": text[:52],
                "routed_model": dec.selected_model,
                "reason": dec.reason,
                "cached": resp.cached,
                "cost_usd": resp.usage.estimated_cost_usd,
            }
        )
    return {
        "project": "03-smart-ai-gateway",
        "calls": results,
        "team_usage": gw.ledger.get_usage("platform-ai"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart AI Gateway CLI")
    parser.add_argument("--demo", action="store_true", help="Run gateway routing and caching demo")
    args = parser.parse_args()
    if args.demo:
        print(json.dumps(run_demo(), indent=2))


if __name__ == "__main__":
    main()
