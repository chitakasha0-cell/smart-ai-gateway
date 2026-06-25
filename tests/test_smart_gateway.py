"""Tests for Project 03: Smart AI Gateway."""

from __future__ import annotations

import unittest

from ai_core.models import ChatMessage, CompletionRequest, ModelTier
from ai_core.telemetry import invoke_asgi
from smart_gateway.api import create_app
from smart_gateway.gateway import SmartGateway


class FailingProvider:
    def complete(self, request: CompletionRequest):
        raise ConnectionError("Primary inference cluster unreachable")


class SmartGatewayTests(unittest.TestCase):
    def test_complexity_router_distinguishes_slm_and_reasoning(self) -> None:
        gw = SmartGateway()
        simple_resp, simple_dec = gw.chat_completions(
            CompletionRequest(model="auto", messages=[ChatMessage(role="user", content="Hi there")]),
            team_id="t1",
        )
        hard_resp, hard_dec = gw.chat_completions(
            CompletionRequest(
                model="auto",
                messages=[
                    ChatMessage(
                        role="user",
                        content=(
                            "Architect a distributed consensus gateway, debug race condition, "
                            "optimize security audit tradeoffs:\n```python\ndef x(): pass\n```"
                        ),
                    )
                ],
            ),
            team_id="t1",
        )
        self.assertEqual(simple_dec.selected_model, ModelTier.SLM.value)
        self.assertEqual(hard_dec.selected_model, ModelTier.REASONING.value)
        self.assertLess(simple_resp.usage.estimated_cost_usd, hard_resp.usage.estimated_cost_usd)

    def test_semantic_cache_hits_on_identical_or_near_duplicate(self) -> None:
        gw = SmartGateway()
        req = CompletionRequest(
            model="auto",
            messages=[ChatMessage(role="user", content="Explain Model Context Protocol briefly.")],
        )
        first, _ = gw.chat_completions(req, team_id="cache-team")
        second, _ = gw.chat_completions(
            CompletionRequest(
                model="auto",
                messages=[ChatMessage(role="user", content="Explain Model Context Protocol briefly")],
            ),
            team_id="cache-team",
        )
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.usage.estimated_cost_usd, 0.0)

    def test_circuit_breaker_falls_back_on_primary_failure(self) -> None:
        gw = SmartGateway(primary_provider=FailingProvider())
        resp, _ = gw.chat_completions(
            CompletionRequest(model="auto", messages=[ChatMessage(role="user", content="Hello")]),
            team_id="failover",
        )
        self.assertTrue(resp.provider.startswith("fallback:"))

    def test_http_endpoint_enforces_team_budget(self) -> None:
        app = create_app(default_budget_usd=0.000003)
        s1, h1, _ = invoke_asgi(
            app,
            "POST",
            "/v1/chat/completions",
            headers={"X-Team-Id": "budgeted"},
            json_body={"model": "auto", "messages": [{"role": "user", "content": "Hello gateway"}]},
        )
        self.assertEqual(s1, 200)
        self.assertEqual(h1["x-cache"], "MISS")

        s2, _, err = invoke_asgi(
            app,
            "POST",
            "/v1/chat/completions",
            headers={"X-Team-Id": "budgeted"},
            json_body={"model": "auto", "messages": [{"role": "user", "content": "Second call"}]},
        )
        self.assertEqual(s2, 429)
        self.assertIn("exhausted budget", err["detail"])

    def test_models_list_usage_and_cli_demo(self) -> None:
        from smart_gateway.cli import run_demo

        app = create_app()
        s_models, _, models_body = invoke_asgi(app, "GET", "/v1/models")
        self.assertEqual(s_models, 200)
        self.assertIn("auto", [m["id"] for m in models_body["data"]])
        demo = run_demo()
        self.assertEqual(demo["project"], "03-smart-ai-gateway")
        self.assertTrue(demo["calls"][1]["cached"])


if __name__ == "__main__":
    unittest.main()
