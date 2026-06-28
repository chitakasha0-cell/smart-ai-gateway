# Smart AI Gateway & Model Router

An OpenAI-compatible **AI Gateway** that cuts inference spend and eliminates single-provider outages through complexity-based SLM routing, semantic similarity caching, automatic circuit-breaker failover, and per-team token budget enforcement.

## Features
- **Complexity-Based Routing (`model="auto"`):** Scores prompt complexity and routes routine tasks to `slm-local-8b` while reserving `frontier-reasoning` for multi-step coding/architecture queries.
- **Semantic Similarity Cache:** Uses cosine similarity over normalized embeddings to serve paraphrased repeat queries with zero upstream cost (`X-Cache: HIT`).
- **Circuit Breaker & Failover:** Opens on repeated upstream failures and automatically falls back to a secondary provider.
- **Per-Team Token & Spend Budgets:** SQLite-persisted cost ledger enforcing `X-Team-Id` spending limits (`429 Budget Exceeded`).

## Quickstart
```bash
PYTHONPATH=src python3 -m smart_gateway.cli --demo
```

## Standalone Setup & Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run unit and integration tests
make test

# Run lint checks
make lint
```

## Optional Live LLM Configuration

Copy `.env.example` to `.env` and set `LLM_BASE_URL` (e.g., Ollama `http://localhost:11434/v1`) or `OPENAI_API_KEY` to switch from `LocalEngineProvider` to a live model backend.
