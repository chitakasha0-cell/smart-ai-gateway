# AGENTS.md — smart-ai-gateway

Repository-scoped conventions following the Agentic AI Foundation (AAIF) `AGENTS.md` standard.

## Principles
- Runs deterministically offline via `ai_core.LocalEngineProvider` without API keys.
- Supports OpenAI, OpenRouter, vLLM, or Ollama via `LLM_BASE_URL` / `OPENAI_API_KEY`.
- All boundaries use strict `pydantic>=2` models and redact secrets in traces.

## Verification
- Tests: `make test`
- Lint: `make lint`
- Demo: `make demo`
