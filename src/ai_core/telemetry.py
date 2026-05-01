"""SQLite trace persistence, sensitive-data redaction, and in-process ASGI test invocation."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import anyio

from ai_core.models import TraceSpan

_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_-]{8,})"),
    re.compile(r"(ghp_[A-Za-z0-9]{10,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]{10,})", re.IGNORECASE),
    re.compile(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)"),
]


def redact_sensitive(text: str) -> str:
    """Mask API tokens, bearer headers, and email addresses before logging."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


class TraceStore:
    """Lightweight SQLite store for agent/gateway observability spans."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                span_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                component TEXT NOT NULL,
                operation TEXT NOT NULL,
                status TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                attributes_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def record(self, span: TraceSpan) -> None:
        """Persist a trace span with sensitive values redacted."""
        safe_attrs = json.loads(redact_sensitive(json.dumps(span.attributes)))
        self._conn.execute(
            """
            INSERT OR REPLACE INTO traces
            (span_id, trace_id, component, operation, status, latency_ms, attributes_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                span.span_id,
                span.trace_id,
                span.component,
                span.operation,
                span.status,
                span.latency_ms,
                json.dumps(safe_attrs),
                span.created_at,
            ),
        )
        self._conn.commit()

    def list_traces(self, component: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Query recorded spans ordered newest-first."""
        if component:
            rows = self._conn.execute(
                "SELECT * FROM traces WHERE component = ? ORDER BY created_at DESC LIMIT ?",
                (component, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "span_id": r["span_id"],
                "trace_id": r["trace_id"],
                "component": r["component"],
                "operation": r["operation"],
                "status": r["status"],
                "latency_ms": r["latency_ms"],
                "attributes": json.loads(r["attributes_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()


async def _call_asgi(
    app: Any,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    query: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_headers: list[tuple[bytes, bytes]] = []
    req_headers = dict(headers or {})
    body = b""
    if json_body is not None:
        body = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("content-type", "application/json")
        req_headers.setdefault("content-length", str(len(body)))

    for k, v in req_headers.items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": urlencode(query or {}).encode("ascii"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            resp_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def invoke_asgi(
    app: Any,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    query: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any]:
    """Synchronously invoke an ASGI app and decode JSON response if applicable."""
    status, resp_headers, raw = anyio.run(
        _call_asgi, app, method, path, headers, json_body, query
    )
    if resp_headers.get("content-type", "").startswith("application/json") and raw:
        return status, resp_headers, json.loads(raw.decode("utf-8"))
    return status, resp_headers, raw.decode("utf-8", errors="replace")
