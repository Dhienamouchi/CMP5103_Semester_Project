"""Pre-flight budget protection (single-process, sequential requests)."""
from __future__ import annotations

from decimal import Decimal

from tot_game24.api.cost_tracker import CostTracker, lookup_price, reservation_cost
from tot_game24.api.schemas import LLMRequest
from tot_game24.config import HARD_BUDGET_CEILING_USD, ConfigError, PricingConfig


class BudgetExceeded(RuntimeError):
    pass


def max_request_cost(pricing: PricingConfig, req: LLMRequest, max_input_tokens: int) -> Decimal:
    """Worst-case cost: the configured input-token limit at the HIGHEST input rate that could
    apply (ordinary, cached or cache-write for the request's cache TTL) plus max output
    tokens at the output rate. Raises PricingNotConfigured when the model has no price."""
    price = lookup_price(pricing, req.provider, req.model)
    return reservation_cost(price, req.params.get("prompt_cache_ttl"), max_input_tokens,
                            req.max_output_tokens)


class BudgetGuard:
    """Spent amount is derived from the tracker ledger, so retries, failed attempts and
    earlier runs (persisted ledger) are all included."""

    def __init__(self, tracker: CostTracker, safety_threshold_usd: Decimal,
                 max_budget_usd: Decimal = HARD_BUDGET_CEILING_USD):
        if not 0 < max_budget_usd <= HARD_BUDGET_CEILING_USD:
            raise ConfigError(f"max budget must be in (0, {HARD_BUDGET_CEILING_USD}]")
        if not 0 < safety_threshold_usd <= max_budget_usd:
            raise ConfigError("safety threshold must be in (0, max budget]")
        self.tracker = tracker
        self.threshold = safety_threshold_usd

    def spent(self) -> Decimal:
        return self.tracker.total_charged()

    def check(self, worst_case_cost: Decimal) -> None:
        spent = self.spent()
        if spent + worst_case_cost > self.threshold:
            raise BudgetExceeded(
                f"request blocked: already charged ${spent} + worst-case ${worst_case_cost} "
                f"would exceed the safety threshold ${self.threshold} "
                f"(remaining ${max(self.threshold - spent, Decimal(0))})")
