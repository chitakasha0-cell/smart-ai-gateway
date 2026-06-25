# Smart AI Gateway & Model Router

An OpenAI-compatible **AI Gateway** that cuts inference spend and eliminates single-provider outages through complexity-based SLM routing, semantic similarity caching, automatic circuit-breaker failover, and per-team token budget enforcement.

## Features
- **Complexity-Based Routing (`model="auto"`):** Scores prompt complexity and routes routine tasks to `slm-local-8b` while reserving `frontier-reasoning` for multi-step coding/architecture queries.
