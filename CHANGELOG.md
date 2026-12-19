# Changelog

## Prompt-cache cost accounting (infrastructure 0.2.1; dataset unchanged at 2.0.0)

- **Prompt caching:** `api.yaml` `prompt_cache_ttl: 30m`; the OpenAI adapter sends `prompt_cache_options={"mode": "implicit", "ttl": "30m"}`. 12-hour caching is not enabled (config rejects it). Other request behaviour unchanged.
- **Usage schema:** `Usage` now carries `cached_tokens`, `cache_write_tokens`, `ttl_30m_tokens`, `ttl_12h_tokens`, `reasoning_tokens` (None when not reported). The adapter parses them from the Responses usage object.
- **Cost calculation:** `compute_cost()` (Decimal) prices ordinary / cached / 30m-write / 12h-write / output tokens and validates the breakdown; `pricing.yaml` (v3) rates are now used (`ModelPrice` has optional cached and cache-write rates).
- **Budget guard:** reservation uses the highest applicable input rate (ordinary, cached, or the TTL's cache-write rate; default TTL 30m) plus output; missing or inconsistent usage after a request is charged at the reservation.
- **Ledger:** `CostRecord` records the token categories, per-category costs, `usage_breakdown_available`, `usage_note` and `charge_basis`; estimated vs provider-reported cost stay separate (OpenAI reports tokens, not dollars).
- **Tests:** 30 new offline tests (179 total); the mock usage helper now supplies cache-token details.
- Package version 0.2.1.

## OpenAI configuration (infrastructure 0.2.0; dataset unchanged at 2.0.0)

- `api/openai_adapter.py`: `OpenAIClient` on the official SDK (`openai==3.73.0`) and the Responses API; reasoning effort from config; `store=False`; SDK retries off; sanitized, retryable/non-retryable error mapping; completed/incomplete/empty/failed response mapping; provider-reported usage recorded (reasoning tokens kept in `raw`).
- `LLMClient`: `ProviderError.retryable` (non-retryable errors are not retried); `request_from_config()` helper. Context validation, context-aware cache, ledger and budget guard unchanged.
- Config: `api.yaml` (openai / gpt-6-luna / medium, budget 10 / threshold 8, `max_output_tokens` 2048), `pricing.yaml` v2 ($0.10 / $0.50 per million tokens, owner-supplied), `.env.example` uses `OPENAI_API_KEY`, `reasoning_effort` config field.
- `tot-game24 smoke-openai [--confirm]`: explicit single-request check; refuses without `--confirm`.
- Dependencies: `openai`, `python-dotenv` pinned; `requirements.lock` regenerated.
- Tests: 25 new offline tests with a scripted fake SDK.
- `pricing.yaml`: added reference-only cached-input and cache-write Standard rates (not yet used by cost accounting); `store=False` code comment narrowed to match the documentation.
- Documentation/metadata cleanup (no code, config-value, price, model or dataset change): `pricing.yaml` marked verified on 2026-12-18 with the official pricing and model-doc URLs; README runtime dependencies corrected (PyYAML, openai, python-dotenv) and setup now leads with the lock-file install; `store=False` clarified as disabling response storage, not guaranteeing zero provider-side retention; `pyproject.toml` version aligned to 0.2.0.

## Mandatory experimental context (infrastructure 0.1.3; dataset unchanged at 2.0.0)

- `CallContext` is now a required argument of `LLMClient.complete()`, `cache_key()`, `ResponseCache.get()` and `ResponseCache.put()` (no defaults).
- `CallContext.validate()` rejects `None` or blank experiment_id, method, puzzle_id, repetition, seed and prompt_version with `ContextError` (0 is a valid repetition/seed). It runs first in `complete()` and in `cache_key()`, so an incomplete context never reaches the cache, the budget guard, the ledger or the provider.
- Tests updated to pass a complete context (`conftest.CTX`); new tests cover every missing field, blank strings, zero values, omitted argument (`TypeError`) and the empty context.

## Cache-identity fix (infrastructure 0.1.2; dataset unchanged at 2.0.0)

- **Critical fix:** `cache_key()` now includes the experimental context (`CallContext`: experiment id, method, puzzle id, repetition, seed, prompt version) in addition to all request fields and `sample_index`. Previously repetition 0/seed 100 and repetition 1/seed 101 of the same prompt shared one cached response.
- `ResponseCache.get/put` take an optional `ctx` (default: empty context); the client passes the call's context. The ledger `request_id` uses the same context-aware key.
- Unchanged: atomic writes, complete-responses-only caching.
- Tests (+12): same run hits (also across fresh clients), different seed/repetition/method/experiment/prompt version/puzzle miss, sample indices independent, ledger ids distinct, incomplete never cached.
- Old cache entries (none exist) would be ignored; delete `outputs/cache/*` if any were created.

## Correction pass (infrastructure 0.1.1, dataset 2.0.0)

- **Cost attribution:** `CallContext` and `CostRecord` now carry method, seed, prompt version, request id (cache key) and sample index; the runner propagates them to every API call. `CostTracker.charged_by(...)` groups charges.
- **Incomplete responses:** truncated/unfinished responses are logged as `incomplete` (not `success`), never cached, and still charged (reported usage, else worst-case reservation).
- **Dataset:** stratified sampling over documented difficulty bands (config `bands`); manifest records seed, band boundaries, quotas, selected counts and ids. Version 2.0.0 replaces the 1.0.0 puzzle set (see `data/README.md`).
- **Repetitions:** `experiment.yaml` has separate `pilot` (1) and `main` (3) repetition settings.
- **Docs:** UTF-8 byte length described as a provisional heuristic, not a guaranteed token bound.
- **Reproducibility:** `requirements.lock` (uv, hashed, universal, Python 3.13) and documented install/update commands.
