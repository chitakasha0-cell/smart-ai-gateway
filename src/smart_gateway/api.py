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
