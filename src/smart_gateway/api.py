"""FastAPI OpenAI-compatible proxy endpoints for Project 03: Smart AI Gateway."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel

from ai_core.models import CompletionRequest, ModelTier
from ai_core.provider import ModelProvider, build_provider
from smart_gateway.gateway import BudgetExceededError, SmartGateway, TeamBudgetLedger


class BudgetUpdate(BaseModel):
    team_id: str
    budget_usd: float


def create_app(
    *,
    primary_provider: ModelProvider | None = None,
    fallback_provider: ModelProvider | None = None,
    default_budget_usd: float = 1.0,
) -> FastAPI:
    app = FastAPI(title="Smart AI Gateway", version="1.0.0")
    primary = primary_provider or build_provider()
    ledger = TeamBudgetLedger(":memory:", default_budget_usd=default_budget_usd)
    gateway = SmartGateway(
        primary_provider=primary,
        fallback_provider=fallback_provider,
        ledger=ledger,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": t.value, "object": "model"} for t in ModelTier]
            + [{"id": "auto", "object": "model"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(
        req: CompletionRequest,
        response: Response,
        x_team_id: str = Header(default="default"),
    ) -> dict[str, Any]:
        try:
            comp, decision = gateway.chat_completions(req, team_id=x_team_id)
        except BudgetExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

        response.headers["X-Cache"] = "HIT" if comp.cached else "MISS"
        response.headers["X-Routed-Model"] = decision.selected_model
        response.headers["X-Routing-Reason"] = decision.reason
        response.headers["X-Estimated-Cost-Usd"] = str(comp.usage.estimated_cost_usd)

        return {
            "id": comp.id,
            "object": "chat.completion",
            "model": comp.model,
            "cached": comp.cached,
            "provider": comp.provider,
            "routing": decision.model_dump(),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": comp.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": comp.usage.model_dump(),
        }

    @app.post("/v1/budgets")
    def set_budget(req: BudgetUpdate) -> dict[str, Any]:
        ledger.set_budget(req.team_id, req.budget_usd)
        return {"team_id": req.team_id, "budget_usd": req.budget_usd}

    @app.get("/v1/usage")
    def usage(team_id: str | None = None) -> dict[str, Any]:
        return {"teams": ledger.get_usage(team_id)}

    return app


app = create_app()
