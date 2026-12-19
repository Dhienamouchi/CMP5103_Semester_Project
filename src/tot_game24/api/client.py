"""Provider-independent client: cache -> budget check -> send (with retries) -> cost log.

Only `_send` is provider specific; `openai_adapter.OpenAIClient` implements it.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Callable

from tot_game24.api.budget_guard import BudgetGuard, max_request_cost
from tot_game24.api.cache import ResponseCache, cache_key
from tot_game24.api.cost_tracker import (CostRecord, CostTracker, UsageUnavailable, compute_cost,
                                         lookup_price)
from tot_game24.api.schemas import CallContext, ChatMessage, LLMRequest, LLMResponse, ProviderError
from tot_game24.config import ApiConfig, PricingConfig


class RequestTooLarge(ValueError):
    pass


def request_from_config(cfg: ApiConfig, messages: tuple[ChatMessage, ...], sample_index: int = 0,
                        max_output_tokens: int | None = None) -> LLMRequest:
    """Build a request from api.yaml defaults. Provider-independent; reasoning effort travels
    in `params`, so it is part of the cache key."""
    cfg.require_model_selected()
    params = {} if cfg.reasoning_effort is None else {"reasoning_effort": cfg.reasoning_effort}
    if cfg.prompt_cache_ttl is not None:  # part of the cache key and of the budget reservation
        params["prompt_cache_ttl"] = cfg.prompt_cache_ttl
    return LLMRequest(cfg.provider, cfg.base_url, cfg.model, tuple(messages), cfg.temperature,
                      max_output_tokens or cfg.max_output_tokens, params, sample_index)


class LLMClient(ABC):
    def __init__(self, cfg: ApiConfig, pricing: PricingConfig, cache: ResponseCache,
                 tracker: CostTracker, guard: BudgetGuard,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.cfg, self.pricing, self.cache = cfg, pricing, cache
        self.tracker, self.guard, self._sleep, self._clock = tracker, guard, sleep, clock

    @abstractmethod
    def _send(self, request: LLMRequest) -> LLMResponse:
        """Perform one HTTP call; raise ProviderError on failure."""

    def complete(self, request: LLMRequest, ctx: CallContext) -> LLMResponse:
        ctx.validate()  # nothing (cache, budget, provider) is touched without full context
        base = dict(provider=request.provider, model=request.model, experiment_id=ctx.experiment_id,
                    puzzle_id=ctx.puzzle_id, repetition=ctx.repetition, method=ctx.method,
                    seed=ctx.seed, prompt_version=ctx.prompt_version,
                    request_id=cache_key(request, ctx), sample_index=request.sample_index)

        hit = self.cache.get(request, ctx)
        if hit is not None:
            u = hit.usage
            self.tracker.record(CostRecord(**base, status="success", cache_hit=True,
                                           input_tokens=u.input_tokens if u else None,
                                           output_tokens=u.output_tokens if u else None,
                                           estimated_cost_usd=Decimal(0), charge_basis="cache_hit"))
            return hit

        # shortcut: UTF-8 bytes >= tokens for byte-level tokenizers, ignoring chat-format
        # overhead; swap in the provider's token counter once one is chosen.
        size = sum(len(m.content.encode("utf-8")) for m in request.messages)
        if size > self.cfg.max_input_tokens:
            raise RequestTooLarge(f"prompt is {size} bytes, over max_input_tokens="
                                  f"{self.cfg.max_input_tokens}")
        worst = max_request_cost(self.pricing, request, self.cfg.max_input_tokens)

        for attempt in range(self.cfg.max_retries + 1):
            self.guard.check(worst)  # every attempt, retries included
            start = self._clock()
            try:
                resp = self._send(request)
            except ProviderError as err:
                self.tracker.record(CostRecord(**base, status="error", cache_hit=False, attempt=attempt,
                                               reserved_max_cost_usd=worst, usage_note=str(err),
                                               latency_s=self._clock() - start,
                                               charge_basis="reserved_worst_case", **err.diagnostics))
                if attempt == self.cfg.max_retries or not err.retryable:
                    raise
                self._sleep(self.cfg.retry_backoff_s * 2 ** attempt)
                continue
            latency = self._clock() - start
            u = resp.usage
            # Truncated/empty responses are paid for but are not successes (and are never cached).
            status = "success" if resp.complete else "incomplete"
            common = dict(**base, status=status, cache_hit=False, attempt=attempt, latency_s=latency)
            if u is None:  # unknown usage: keep the worst case charged rather than guess
                rec = CostRecord(**common, reserved_max_cost_usd=worst, usage_breakdown_available=False,
                                 usage_note="provider reported no usage", charge_basis="reserved_worst_case")
            else:
                reported = dict(input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                                cached_tokens=u.cached_tokens, cache_write_tokens=u.cache_write_tokens,
                                ttl_30m_tokens=u.ttl_30m_tokens, ttl_12h_tokens=u.ttl_12h_tokens,
                                reasoning_tokens=u.reasoning_tokens,
                                provider_cost_usd=None if u.provider_cost_usd is None
                                else Decimal(u.provider_cost_usd))
                try:
                    bd = compute_cost(lookup_price(self.pricing, request.provider, request.model), u)
                except UsageUnavailable as why:  # inconsistent/missing details: charge the reservation
                    rec = CostRecord(**common, **reported, reserved_max_cost_usd=worst,
                                     usage_breakdown_available=False, usage_note=str(why),
                                     charge_basis="provider_reported" if u.provider_cost_usd is not None
                                     else "reserved_worst_case")
                else:
                    rec = CostRecord(
                        **common, **reported, estimated_cost_usd=bd.total,
                        ordinary_input_tokens=bd.ordinary_input_tokens,
                        ordinary_input_cost_usd=bd.ordinary_input_cost,
                        cached_input_cost_usd=bd.cached_input_cost,
                        cache_write_30m_cost_usd=bd.cache_write_30m_cost,
                        cache_write_12h_cost_usd=bd.cache_write_12h_cost,
                        output_cost_usd=bd.output_cost, usage_breakdown_available=True,
                        charge_basis="provider_reported" if u.provider_cost_usd is not None
                        else "estimated_from_usage")
            self.tracker.record(rec)
            self.cache.put(request, resp, ctx)  # no-op unless the response is complete
            return resp
        raise AssertionError("unreachable")
