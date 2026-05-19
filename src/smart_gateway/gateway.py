"""Smart AI Gateway core: circuit breaker failover, SQLite team budgets, and telemetry."""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_core.models import CompletionRequest, CompletionResponse, TraceSpan
from ai_core.provider import LocalEngineProvider, ModelProvider
from ai_core.telemetry import TraceStore
from smart_gateway.router import ComplexityRouter, RoutingDecision, SemanticCache


class BudgetExceededError(RuntimeError):
    """Raised when a team exceeds its configured USD budget."""


class TeamBudgetLedger:
    """SQLite-persisted per-team usage, cache savings, and budget enforcement."""

    def __init__(self, db_path: str | Path = ":memory:", default_budget_usd: float = 1.0) -> None:
        self.db_path = str(db_path)
        self.default_budget_usd = default_budget_usd
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS team_usage (
                team_id TEXT PRIMARY KEY,
                budget_usd REAL NOT NULL,
                spent_usd REAL NOT NULL DEFAULT 0.0,
                saved_usd REAL NOT NULL DEFAULT 0.0,
                requests INTEGER NOT NULL DEFAULT 0,
                cache_hits INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.commit()

    def set_budget(self, team_id: str, budget_usd: float) -> None:
        self._conn.execute(
            """
            INSERT INTO team_usage (team_id, budget_usd) VALUES (?, ?)
            ON CONFLICT(team_id) DO UPDATE SET budget_usd = excluded.budget_usd
            """,
            (team_id, budget_usd),
        )
        self._conn.commit()

    def ensure_within_budget(self, team_id: str) -> None:
        row = self._conn.execute(
            "SELECT budget_usd, spent_usd FROM team_usage WHERE team_id = ?",
            (team_id,),
        ).fetchone()
        if row is None:
            self.set_budget(team_id, self.default_budget_usd)
            return
        if float(row["spent_usd"]) >= float(row["budget_usd"]):
            raise BudgetExceededError(
                f"Team '{team_id}' exhausted budget ({row['spent_usd']:.6f} >= {row['budget_usd']:.6f} USD)."
            )

    def record(
        self,
        team_id: str,
        *,
        spent_usd: float,
        saved_usd: float,
        tokens: int,
        cache_hit: bool,
    ) -> None:
        self.ensure_within_budget_row(team_id)
        self._conn.execute(
            """
            UPDATE team_usage
            SET spent_usd = spent_usd + ?,
                saved_usd = saved_usd + ?,
                requests = requests + 1,
                cache_hits = cache_hits + ?,
                total_tokens = total_tokens + ?
            WHERE team_id = ?
            """,
            (spent_usd, saved_usd, 1 if cache_hit else 0, tokens, team_id),
        )
        self._conn.commit()

    def ensure_within_budget_row(self, team_id: str) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM team_usage WHERE team_id = ?", (team_id,)
        ).fetchone()
        if row is None:
            self.set_budget(team_id, self.default_budget_usd)

    def get_usage(self, team_id: str | None = None) -> list[dict[str, Any]]:
        if team_id:
            rows = self._conn.execute(
                "SELECT * FROM team_usage WHERE team_id = ?", (team_id,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM team_usage ORDER BY team_id").fetchall()
        return [dict(r) for r in rows]


@dataclass
class CircuitBreaker:
    """Tracks consecutive upstream errors and opens circuit temporarily."""

    failure_threshold: int = 2
    cooldown_seconds: float = 30.0
    failures: int = 0
    opened_at: float | None = None

    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if time.monotonic() - self.opened_at >= self.cooldown_seconds:
            self.failures = 0
            self.opened_at = None
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()


class SmartGateway:
    """Unified gateway combining routing, caching, failover, budgets, and traces."""

    def __init__(
        self,
        primary_provider: ModelProvider | None = None,
        fallback_provider: ModelProvider | None = None,
        router: ComplexityRouter | None = None,
        cache: SemanticCache | None = None,
        ledger: TeamBudgetLedger | None = None,
        traces: TraceStore | None = None,
    ) -> None:
        self.primary = primary_provider or LocalEngineProvider()
        self.fallback = fallback_provider or LocalEngineProvider()
        self.router = router or ComplexityRouter()
        self.cache = cache or SemanticCache()
        self.ledger = ledger or TeamBudgetLedger()
        self.traces = traces or TraceStore(":memory:")
        self.primary_breaker = CircuitBreaker()

    def chat_completions(
        self,
        request: CompletionRequest,
        *,
        team_id: str = "default",
    ) -> tuple[CompletionResponse, RoutingDecision]:
        self.ledger.ensure_within_budget(team_id)
        decision = self.router.select_model(request.model, request.messages)
        routed_req = request.model_copy(update={"model": decision.selected_model})

        cached = self.cache.lookup(decision.selected_model, request.messages)
        if cached is not None:
            saved_est = max(0.0002, (cached.usage.total_tokens / 1000.0) * 0.002)
            self.ledger.record(
                team_id,
                spent_usd=0.0,
                saved_usd=round(saved_est, 6),
                tokens=0,
                cache_hit=True,
            )
            self.traces.record(
                TraceSpan(
                    trace_id=cached.id,
                    span_id=f"gw-{uuid.uuid4().hex[:8]}",
                    component="smart-gateway",
                    operation="cache_hit",
                    latency_ms=cached.latency_ms,
                    attributes={"team_id": team_id, "model": decision.selected_model},
                )
            )
            return cached, decision

        used_fallback = False
        if not self.primary_breaker.is_open():
            try:
                resp = self.primary.complete(routed_req)
                self.primary_breaker.record_success()
            except Exception:  # noqa: BLE001
                self.primary_breaker.record_failure()
                resp = self.fallback.complete(routed_req)
                used_fallback = True
        else:
            resp = self.fallback.complete(routed_req)
            used_fallback = True

        if used_fallback:
            resp = resp.model_copy(update={"provider": f"fallback:{resp.provider}"})

        self.cache.store(decision.selected_model, request.messages, resp)
        self.ledger.record(
            team_id,
            spent_usd=resp.usage.estimated_cost_usd,
            saved_usd=0.0,
            tokens=resp.usage.total_tokens,
            cache_hit=False,
        )
        self.traces.record(
            TraceSpan(
                trace_id=resp.id,
                span_id=f"gw-{uuid.uuid4().hex[:8]}",
                component="smart-gateway",
                operation="failover" if used_fallback else "upstream_call",
                latency_ms=resp.latency_ms,
                attributes={
                    "team_id": team_id,
                    "model": decision.selected_model,
                    "reason": decision.reason,
                    "cost_usd": resp.usage.estimated_cost_usd,
                },
            )
        )
        return resp, decision
