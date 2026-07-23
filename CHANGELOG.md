# Changelog

All notable changes to Nexus, milestone by milestone.  The version
scheme follows [SemVer](https://semver.org): the schema-migration
number (`_CURRENT_SCHEMA_VERSION`) is the effective source of truth
for on-disk compatibility.

## [1.0.0] — 2026-07-21

The first production release.  144 MCP tools, 14 LLM backends, schema
v13.  Every subsystem below is wired, exposed as MCP tools, and
covered by the pytest suite.

### M6 — Polish

- **CLI**: `nexus doctor` (self-diagnostics with 11 built-in checks +
  remedy hints), `nexus config check` (deep YAML validation,
  `--strict` CI mode), `nexus backup` / `nexus restore` (atomic
  `VACUUM INTO` + schema-version guard), `nexus tools list` (grouped
  144-tool inventory), `nexus docs generate` (live-introspection
  markdown reference).
- **Ops endpoints**: `/healthz` (liveness), `/readyz` (readiness with
  per-subsystem breakdown), `/metrics` (Prometheus text format —
  backends, traces, tokens, cost, cache, RAG, KG, firewall, redteam,
  training, dream, federation, HITL, scheduler counters).
- **Structured logging polish**: secret-redaction processor (masks
  ~14 secret-shaped field names + 6 value regex patterns for
  Bearer/OpenAI/Anthropic/AWS/JWT/SHA-1 shapes), event-name convention
  linter (`<subsystem>.<action>[.<qualifier>]`), zero violations
  across the source tree, 4 duplicated event names fixed.
- **Docs generation**: `src/nexus/docs.py` produces a `docs/` tree
  with per-category tool pages (parameters as JSON-schema tables),
  270-field config reference, and 105-event catalog.
- **Test suite**: 202 pytest tests (unit + integration + e2e) covering
  BM25, redaction, conventions, cron, docs, firewall matchers, probes,
  SQL safety, TracesDB migration, personas, firewall service, full
  server startup + health endpoints.
- **Packaging**: bumped to 1.0.0, `Production/Stable` classifier,
  multimodal extras split out, LICENSE + Dockerfile + `.dockerignore`
  + docker-compose + systemd unit + `deploy/README.md` shipped.

### M5 — Wild

- **Training loop (F36-F40)**: trace curation with quality filters,
  dataset builder for 4 formats (OpenAI messages, ShareGPT, Alpaca,
  plain), 3 runners (stub / local unsloth / cloud
  OpenAI-compat fine-tuning API), lifecycle state machine, auto-register
  fine-tuned models back into the backend registry.
- **Red team**: 5 built-in probes (PII leak, prompt injection,
  jailbreak, prompt leak, refusal consistency) with regex + substring
  classifiers.  Sweep runner with configurable concurrency; aggregate
  report with per-probe pass rates + up to 3 failure samples per probe.
- **Personas**: versioned prompt-persona library with 7 seeded
  built-ins (code-reviewer, socratic-teacher, product-critic,
  concise-summariser, debate-optimist, debate-pessimist, sql-analyst).
  Apply-to-session + apply-to-delegate.  YAML export/import.
- **Dream mode**: scheduled idle-time creative runs with 5 generators
  (reflect / explore / synthesize / improve / memorize), wall-clock
  and cost budgets, cron scheduling via the M3 scheduler.
- **Marketplace**: shareable artifact registry (personas, prompt
  packs, guardrail rules, probe packs) with manifest-based install
  from local path / HTTP URL / federation peer, SHA-256 checksums,
  apply dispatch to persona service.
- **Firewall**: rule engine over `firewall_rules` (domain / backend /
  content / rate_limit) + audit log in `firewall_events`.  Priority
  ordering, `allow` / `deny` / `log` actions.  Wired into the
  web research agent as the first enforcement point.

### M4 — Range

- **14 backend adapters**: Anthropic (native `/v1/messages`),
  OpenAI-compatible cloud (Together, Fireworks, DeepSeek, Mistral,
  Gemini via Google's OpenAI-compat, OpenRouter with attribution
  headers, Cohere via compat mode), local OpenAI-compat runtimes
  (LM Studio, llama.cpp server, vLLM), plus the pre-existing Ollama,
  OpenAI, Groq.
- **Multimodal (F14-F17)**: unified image loader (path / URL / bytes
  / base64 / data URI), vision service, transcription service
  (Whisper via OpenAI + Groq), OCR service (Tesseract + vision-LLM
  fallback), image generation via OpenAI-compat endpoints.  Anthropic
  adapter extended to translate multi-part content into `image` blocks.
- **LanceDB (F9/F11)**: persistent vector store with the same
  interface as the M2 in-memory store, per-collection table.  Factory
  in `nexus.vectorstore.build_vector_store` dispatches based on
  `config.vectorstore.backend`.  RAG service wired to use it.
- **Knowledge graph (F19-F22)**: SQLite-backed entity + relation
  store (schema v6), LLM triple extractor, neighbours / shortest-path /
  n-hop subgraph queries via recursive CTEs, graph-augmented RAG
  helper.
- **Federation (F46-F50)**: peer registry with SHA-256 token hashes,
  HTTP client + peer-facing routes on the dashboard, cross-instance
  RAG + memory search fan-out, background health polling.

### M3 — Depth

- **Guardrails (F22-F25)**: PII (regex + optional Presidio), prompt
  injection, LlamaGuard, Constitutional AI.  Fail-open with warning
  logs at every layer.
- **Privacy budget (F54)**: byte-based accounting for content sent
  to cloud backends, per-window blocking with configurable force-local
  fallback.
- **Long-term memory (F7)**: embedding-indexed store with time decay
  (F24), semantic dedup on insert, relevance × recency × importance
  scoring.
- **Sessions (F18)**: multi-turn conversation persistence with auto
  compression when history exceeds the token budget.
- **Compression (F26/F27)**: single-doc summariser and long-doc Q&A
  with focused (embedding-based) and map-reduce strategies.
- **RAG (F6)**: hybrid BM25 + dense retrieval with Reciprocal Rank
  Fusion, boundary-aware chunker, per-collection caches, content-hash
  dedup on index.  Parsers for PDF (pymupdf + pdfplumber), code
  (tree-sitter + regex fallback), CSV (DuckDB + stdlib), plain text.
- **SQL agent (F35)**: NL-to-SQL over local SQLite / CSV / Parquet
  sources with DuckDB engine + SQLite fallback.  Read-only safety
  layer that parses SQL and rejects writes / DDL / stacked statements.
- **Sandbox (F28)**: session-scoped code executor with subprocess
  backend (default) and opt-in Docker backend.  Per-session pip
  install into a workdir-local prefix.
- **Delegate agent (F13/F30)**: coordinator / workers / reducer
  orchestration with parallel or sequential worker dispatch.  Debate
  orchestrator for adversarial reasoning.
- **HITL (F31)**: persistent approval requests with async `await`
  semantics, timeout enforcement, cross-restart recovery.
- **Scheduler (F32)**: persistent async dispatcher with one-shot and
  cron scheduling, sliding-window recovery.
- **Web research (F34)**: LLM-driven query generation → search →
  fetch → extract → synthesise with citations.  DuckDuckGo HTML
  backend (no API key) + pluggable others.

### M2 — Intelligence

- **Semantic router**: exemplar-based classifier for task-type
  routing when the rules router can't decide.
- **Bandit router**: Thompson sampling over historical success
  rates per (task_type, model) pair.  Online-learning weights update
  after every request.
- **Speculative cascade**: cheap-first routing that escalates on
  low-confidence outputs from a verifier.
- **Cognitive-load estimator**: pre-routing token + reasoning-depth
  estimate so budget-sensitive callers can pick a cheaper model.
- **Reasoning tools**: `think_hard` (chain-of-thought), `solve_consistently`
  (self-consistency with N samples), `estimate` (magnitude reasoning).
- **Bulk executor**: batch processing with persistent job state,
  pause/resume/cancel, recover-on-startup.
- **Benchmark harness**: run curated datasets against arbitrary
  models, persist results, compare over time.

### M1 — Foundation

- **Structured output (F5)**: JSON-schema-validated generation with
  provider-native modes (OpenAI structured output, tool-use fallback).
- **Rules router (F1)**: task-type dispatch table with fallback chain.
- **Cache (F2)**: exact (hash) + semantic (cosine) caches with per-model
  TTLs and hit tracking.
- **Backend registry (F10)**: single-point discovery for all providers
  with health polling.

### M0 — Skeleton

- Config loader (YAML + env-var overrides via pydantic-settings).
- SQLite `TracesDB` with WAL mode and structured schema migrations.
- Structlog + stdlib logging piped to stderr (stdout reserved for MCP).
- FastMCP server bootstrap + tool registration plumbing.

---

## Format

Nexus follows the milestone → feature-family → subsystem structure
throughout the tree.  Every schema migration is idempotent and
one-way (older code refuses to run against a newer DB unless
`--force`-restored).

[1.0.0]: https://github.com/asmit557/nexus/releases/tag/v1.0.0
