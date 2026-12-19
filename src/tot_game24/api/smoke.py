"""Explicitly invoked, single, tiny paid request through the normal client stack."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from tot_game24.api.budget_guard import BudgetGuard
from tot_game24.api.cache import ResponseCache
from tot_game24.api.client import request_from_config
from tot_game24.api.cost_tracker import CostTracker
from tot_game24.api.openai_adapter import OpenAIClient
from tot_game24.api.schemas import CallContext, ChatMessage
from tot_game24.config import load_api_config, load_experiment_config, load_pricing_config

SMOKE_CONTEXT = CallContext("smoke-test", "smoke", 0, "smoke", 0, "smoke-v1")
SMOKE_MAX_OUTPUT_TOKENS = 512  # room for medium reasoning tokens; worst case costs a fraction of a cent


def run_smoke_test(config_dir: str | Path = "configs", sdk_client: Any = None) -> int:
    cfg_dir = Path(config_dir)
    api = load_api_config(cfg_dir / "api.yaml")
    api.require_model_selected()
    pricing = load_pricing_config(cfg_dir / "pricing.yaml")
    exp = load_experiment_config(cfg_dir / "experiment.yaml")
    tracker = CostTracker(exp.cost_log_path)
    guard = BudgetGuard(tracker, api.safety_threshold_usd, api.max_budget_usd)
    client = OpenAIClient(api, pricing, ResponseCache(exp.cache_dir), tracker, guard,
                          sdk_client=sdk_client)
    request = request_from_config(api, (ChatMessage("user", "Reply with the single word: OK"),),
                                  max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)
    before = len(tracker.records)
    response = client.complete(request, SMOKE_CONTEXT)
    rec = tracker.records[before:][-1]
    print(f"model={request.model} effort={api.reasoning_effort} cache_hit={rec.cache_hit} "
          f"status={rec.status} finish_reason={response.finish_reason}")
    print(f"reply: {response.text!r}")
    print(f"tokens: input={rec.input_tokens} output={rec.output_tokens}")
    print(f"charged this call: ${rec.charge} | total charged: ${guard.spent()} "
          f"(threshold ${guard.threshold})")
    return 0 if rec.status == "success" else 1
