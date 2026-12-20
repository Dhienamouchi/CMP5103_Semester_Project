# tot-game24

A small reproduction study of **Tree of Thoughts (breadth-first search)** on the **Game of 24**. ToT is implemented and tested offline but **was not evaluated** (API request limit).

> Yao et al. (2023), *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*, NeurIPS 2023.
> [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html) ·
> [Presentation](https://neurips.cc/virtual/2023/oral/73874) · [arXiv:2305.10601](https://arxiv.org/abs/2305.10601)

## Research objective

Reproduce and study Tree of Thoughts with BFS on Game of 24 under a total API budget of at most **US$10**.

**Report:** [PDF](docs/REPORT_FINAL.pdf) ([source](docs/REPORT_FINAL.md)) · **Results:** [results/tables.md](results/tables.md) · **Third-party code:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

[docs/REPORT.md](docs/REPORT.md) is an earlier, superseded draft; the PDF above is the submitted report.

## Models

The project can run with more than one model. Pick one in the browser dashboard, [ToT Lab](#tot-lab-local-dashboard),
on the `experiment-ui` branch:

| Model | Provider | Key in `.env` | Config |
|---|---|---|---|
| `gpt-6-luna` (default; the only model in the report) | OpenAI | `OPENAI_API_KEY` | `configs/api.yaml` |
| `deepseek-flash` | DeepSeek | `DEEPSEEK_API_KEY` | `configs/api_deepseek.yaml` |
| `deepseek-v4-pro` | DeepSeek | `DEEPSEEK_API_KEY` | `configs/api_deepseek_pro.yaml` |

To add another model from one of these providers, add a `configs/api_<name>.yaml` and its price in
`configs/pricing.yaml`. Other providers work only if they offer an OpenAI-compatible Responses API, and need their
key variable added in `openai_adapter.py`. The command line uses `configs/api.yaml` only.

## Reproduce the report (offline, no API key)

PowerShell, Python 3.11+:

```powershell
git clone https://github.com/Dhienamouchi/CMP5103_Semester_Project
cd CMP5103_Semester_Project
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps -e .
python -m pytest
python scripts/make_results.py       # results/tables.md, summaries, checksums, report tables
python scripts/analyze_verdicts.py   # results/verdict_parsing.md
python scripts/make_figures.py       # docs/figures/*.svg
python scripts/make_pdf.py           # docs/REPORT_FINAL.pdf (needs Edge or Chrome)
git status                           # only the PDF may differ (it embeds a timestamp)
```

The committed data in `results/data/` is listed with SHA-256 checksums in `results/SHA256SUMS`. To check a file before running anything: `Get-FileHash results\data\cot-01.jsonl`.

## Current status

| Component | Status |
|---|---|
| Solver, validator, seeded dataset | implemented, tested |
| API client, cache, cost ledger, budget guard, OpenAI adapter | implemented, tested |
| IO and CoT | implemented; run on 10 puzzles |
| ToT-BFS | implemented and tested offline; **not evaluated** (request rate limit) |
| CoT self-consistency | not implemented |
| Summariser and result tables | implemented |

## Running experiments (paid)

```powershell
tot-game24 pilot-io --method io      --experiment-id <new-id> --confirm
tot-game24 pilot-io --method cot     --experiment-id <new-id> --confirm
tot-game24 pilot-io --method tot_bfs --breadth 5 --experiment-id <new-id> --confirm
tot-game24 summarize-io --experiment-id <id>
python scripts/make_results.py
```

Without `--confirm` nothing is sent. An experiment ID cannot be used twice. ToT is estimated (not
measured) to need from about 60 (b=1) to a few hundred (b=5) requests per puzzle, so check your
account's request limits first. `make_results.py` is offline and works from the committed `results/data/`.

## ToT Lab (local dashboard)

A browser view of the experiments above. It runs them through the same `run_pilot` code as the CLI.

```powershell
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps -e .
python -m tot_game24.web            # from the repository root; then open http://127.0.0.1:8000
```

Viewing sends nothing. Starting an experiment sends **paid** requests with the key in `.env`, after a confirmation
box, under the same budget guard and cost ledger as the CLI.

- It reads `outputs/raw/` (results and ledger), not `results/`. A fresh clone therefore starts empty, with nothing
  counted against the budget.
- Launch details and logs are written to `outputs/dashboard/` (ignored by git).
- Models: `gpt-6-luna` (default), `deepseek-flash` or `deepseek-v4-pro` (`configs/api_deepseek*.yaml`; DeepSeek needs
  `DEEPSEEK_API_KEY`). All count against the same budget. The CLI uses `api.yaml` only.
- Available: `io`, `cot`, `tot_bfs` on the 10 frozen pilot puzzles; 1 to 5 repetitions. `cot_sc` is not implemented.
  Reasoning effort is fixed by the methods.
- One experiment runs at a time. Do not run a CLI experiment or a second server alongside it: the budget guard does
  not see another process's spending while running.
- **Stop run** (or Ctrl+C) lets the request in flight finish, with any retries, and sends nothing more. An unfinished
  puzzle is left not evaluated, and nothing resumes on restart.
- ToT has no total cost estimate, because its number of calls depends on the replies.

## Repository structure

```text
configs/        dataset.yaml, api.yaml, pricing.yaml, experiment.yaml, pilot_io.yaml
data/           puzzles.json, dataset_manifest.json, README.md
src/tot_game24/
  config.py     typed + validated config loaders
  cli.py        command line (dataset, config check, smoke test, pilot runs, summaries)
  game24/       puzzles.py (generator, manifest), solver.py, validator.py
  api/          schemas, client (provider-independent), cache, cost_tracker, budget_guard,
                openai_adapter (all OpenAI-specific code), smoke (one-request check)
  methods/      io, cot, tot_bfs, prompts, extraction; cot_sc placeholder
  experiments/  runner.py, pilot.py
  reporting/    summarize.py (validation and cost summary)
scripts/        make_results, analyze_verdicts, make_figures, make_pdf; extract_probe_replies (needs the
                local cache); fill_missing (one-off, paid)
results/        committed raw data, summaries, tables, checksums
docs/           reports and figures
tests/          offline test suite (network sockets are blocked during tests)
outputs/        cache/, raw/, processed/ (contents git-ignored)
```

`config.py`, `cli.py` and `methods/base.py` are the shared configuration, command and method interfaces.

## Requirements

Windows 11, PowerShell, Python 3.11+ (developed and tested on 3.13). Runtime dependencies: PyYAML, openai (official SDK) and python-dotenv; `ui`: fastapi and uvicorn; dev: pytest, fastapi and uvicorn. Direct versions are pinned in `pyproject.toml`; `requirements.lock` pins the full transitive set with hashes (runtime + dev, resolved for Python 3.13).

> The project lives in a OneDrive folder here; consider excluding `.venv` from sync, or clone outside OneDrive.

## Setup (PowerShell, from the repository root)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --require-hashes -r requirements.lock   # exact, hash-verified runtime + dev packages
python -m pip install --no-deps -e .                           # the project itself (editable); its dependencies are already installed
```

`requirements.lock` is the recommended, reproducible install. A looser alternative that resolves only the direct pins in `pyproject.toml` (transitive packages may differ) is `python -m pip install -e ".[dev]"`.

Update the lock after changing dependencies in `pyproject.toml` (requires [uv](https://docs.astral.sh/uv/); `requirements.lock` is cross-platform and targets Python 3.13):

```powershell
uv pip compile pyproject.toml --extra dev --universal --generate-hashes --python-version 3.13 -o requirements.lock
```

## Commands

```powershell
python -m pytest                  # run all tests (offline)
tot-game24 check-config           # validate configs/*.yaml
tot-game24 generate-dataset       # regenerate data/puzzles.json + data/dataset_manifest.json
tot-game24 verify-dataset         # regenerate in memory and compare with committed files (exit 1 on mismatch)
```

## Configuration

All settings live in `configs/` and are validated on load.

- `dataset.yaml`: dataset version, seed, number range (1-13), explicit `allow_repeats` policy, puzzle count, difficulty metric and the difficulty bands with per-band sample counts.
- `api.yaml`: provider `openai`, base URL `https://api.openai.com/v1`, model `gpt-6-luna`, `reasoning_effort: medium` (the methods override it with `none`; sent as `reasoning.effort`; `temperature` is then omitted because reasoning models do not take it), token limits, retries, and budget (`max_budget_usd: 10`, `safety_threshold_usd: 8`). `max_output_tokens` includes reasoning tokens, so keep headroom. `prompt_cache_ttl: 30m` turns on implicit prompt caching with a 30-minute TTL (sent as `prompt_cache_options={"mode": "implicit", "ttl": "30m"}`); 12-hour caching is deliberately not enabled and the config rejects it.
- `pricing.yaml`: versioned price table in USD per million tokens. Current entry: `gpt-6-luna` Standard tier, $0.10 input / $0.50 output, verified 2026-12-18 against the official [pricing page](https://developers.openai.com/api/docs/pricing) and [model page](https://developers.openai.com/api/docs/models/gpt-6-luna.md); re-check if the date gets stale, because the budget guard trusts these numbers. The file also holds the Standard prompt-caching rates (cached input $0.01, 30-minute cache write $0.125, 12-hour cache write $0.25 per million tokens), which the cost calculation uses.
- `experiment.yaml`: experiment id and prompt version (unset), method list, output paths, and separate repetition settings: `pilot.repetitions: 1` (cheap sanity run) and `main.repetitions: 3` (independent repetitions, each with its own seed, for stochastic methods so variance can be reported).

## Dataset

Version 2.0.0: a seeded, stratified sample of 100 puzzles over three difficulty bands (by exact solution count), independently generated from a fixed seed; it is **not** the original paper's 4nums.com test set and makes no claim of equivalence. Protocol, manifest fields, and difficulty definition are in [data/README.md](data/README.md). Ground truth (solutions) is never stored in `puzzles.json`; the manifest holds only per-puzzle solution *counts*.

## API infrastructure

`api/client.py` defines the provider-independent `LLMClient`; `api/openai_adapter.py` (`OpenAIClient`) implements only `_send` using the official `openai` SDK and `client.responses.create`. SDK retries are disabled so that every retry passes the budget guard. Provider errors are converted to `ProviderError` with a sanitized message (never the SDK text, which can echo key fragments); bad credentials, invalid requests and exhausted quota are marked non-retryable. Usage is taken from the response (`input_tokens`, `output_tokens`, which include reasoning tokens; reasoning tokens are also stored in the cached `raw`). Requests are sent with `store=False`, which turns off Responses API object storage (the response is not saved for later retrieval). It is not a promise of zero provider-side retention: OpenAI may still retain request data under its own data-controls and abuse-monitoring policies or your organization's settings, so check those before sending sensitive material. `complete()` then:

1. Looks up the on-disk cache. The key hashes provider, base URL, model, full messages, temperature, max output tokens, extra params, sample index **and the experimental context** (experiment id, method, puzzle id, repetition, seed, prompt version). Different providers/models never share entries, and repetitions with different seeds never reuse each other's response; re-running the exact same run does reuse its cache. The same key is the ledger's `request_id`. The context is mandatory: `complete()`, `cache_key()` and the cache methods raise `ContextError` if any of experiment id, method, puzzle id, repetition, seed or prompt version is missing, so a call can never reach the provider without full experimental identity. Only complete (`finish_reason == "stop"`) responses are cached; failures and truncated outputs are not.
2. Computes the worst-case reservation: `max_input_tokens` at the **highest input rate that could apply** (ordinary, cached, or the cache-write rate for the request's TTL; an unspecified TTL is treated as the provider default, 30 minutes) plus `max_output_tokens` at the output rate. Changing the caching setting changes the reservation before anything is sent. A missing price raises `PricingNotConfigured` and nothing is sent.
3. Before **every attempt, including retries**, `BudgetGuard` blocks the call if charged-so-far + worst case would exceed the safety threshold.
4. Appends a ledger record (`outputs/raw/cost_log.jsonl`) with the total input/output tokens, the provider-reported breakdown (cached, cache-write, 30-minute and 12-hour write, reasoning tokens), the per-category costs, latency, experiment/method/seed/puzzle/repetition ids and cache-hit status. Missing details stay `null`; they are never invented. OpenAI responses report tokens, **not dollars**: `estimated_cost_usd` is our calculation from tokens × the configured prices, `provider_cost_usd` stays `null` unless a provider reports a cost, and `charge_basis` says which figure was charged. If usage is absent, details are missing, or the breakdown is inconsistent, the conservative reservation is charged and the record has `usage_breakdown_available: false` plus a `usage_note`. A failed request is recorded with `charge_basis: reserved_worst_case`, the sanitized message in `usage_note` and, where available, `http_status`, `error_class`, `error_type`, `error_code`, `error_param` and `provider_request_id` (OpenAI's request ID; `request_id` is the cache key). Records written before these fields existed still load.

   **Cost calculation** (Decimal, per million tokens): `ordinary = input − cached − cache_write`; cost = ordinary × $0.10 + cached × $0.01 + 30-minute writes × $0.125 + 12-hour writes × $0.25 + output × $0.50. Writes are billed through their TTL components only (`cache_write_tokens` is used for validation, never added again); reasoning tokens are part of the output tokens and not billed separately. Token counts must be non-negative, the 30m + 12h writes must equal `cache_write_tokens`, and cached + writes must not exceed the input tokens.

Responses that did not finish (`finish_reason != "stop"`, e.g. truncated by `length`) are logged with status `incomplete`, are never cached, and are still charged (reported usage, else the worst-case reservation). Every ledger record carries experiment id, method, seed, prompt version, puzzle id, repetition, sample index and a request id (the cache key), so costs can be grouped with `CostTracker.charged_by(...)`.

Limits:
- **Provisional input-token estimate.** Until tokenizer-based counting is added, the worst-case reservation uses the configured `max_input_tokens`, and requests whose prompt exceeds it in UTF-8 bytes are rejected. Byte length is a rough, conservative-in-practice heuristic, **not a guaranteed token upper bound** (it ignores chat-format overhead and tokenizer differences). Tokenizer-based counting is still to do.
- The guard assumes one process sending requests sequentially.

## API key security

The key is read from the `OPENAI_API_KEY` environment variable, or from `.env` (git-ignored) if the variable is not set. It is never printed, logged, cached or written to the ledger. Never commit it or paste it into configs, issues or chats.

```powershell
Copy-Item .env.example .env
notepad .env        # replace your-api-key-here with your key; save and close
```

No key is needed to install or run the tests; tests use a mocked SDK and block all sockets.

## OpenAI smoke test

Nothing runs experiments or sends paid requests automatically. This one explicit command sends **one** tiny request ("Reply with the single word: OK", output cap 512 tokens, worst case well under one cent) through the normal stack: context validation, cache, budget guard, adapter, cost ledger (`outputs/raw/cost_log.jsonl`). Use experiment id `smoke-test`; re-running it is served from the cache at no cost.

```powershell
tot-game24 smoke-openai            # prints a notice and sends nothing
tot-game24 smoke-openai --confirm  # sends the single paid request
```

It prints the reply, the provider-reported token counts, the cost charged and the running total. If it fails, check `OPENAI_API_KEY`, that the model is available to your account, and the printed error class/HTTP status.
