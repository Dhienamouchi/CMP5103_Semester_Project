"""Usage/cost ledger and Decimal cost calculation. Costs are estimated from provider-reported
token counts and the configured prices; unknown values stay None (never invented)."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from tot_game24.api.schemas import Usage
from tot_game24.config import ModelPrice, PricingConfig

_MILLION = Decimal(1_000_000)
_DEC_FIELDS = ("estimated_cost_usd", "provider_cost_usd", "reserved_max_cost_usd",
               "ordinary_input_cost_usd", "cached_input_cost_usd", "cache_write_30m_cost_usd",
               "cache_write_12h_cost_usd", "output_cost_usd")


class PricingNotConfigured(RuntimeError):
    pass


class UsageUnavailable(ValueError):
    """Usage details are missing or inconsistent, so an exact cost cannot be computed."""


def lookup_price(pricing: PricingConfig, provider: str, model: str) -> ModelPrice:
    price = pricing.lookup(provider, model)
    if price is None:
        raise PricingNotConfigured(
            f"no price configured for provider={provider!r} model={model!r} in pricing.yaml; "
            "add a verified entry before sending paid requests")
    return price


def estimate_cost(pricing: PricingConfig, provider: str, model: str,
                  input_tokens: int, output_tokens: int) -> Decimal:
    """Plain input/output cost (no prompt-cache categories)."""
    price = lookup_price(pricing, provider, model)
    return (price.input_usd_per_million_tokens * input_tokens
            + price.output_usd_per_million_tokens * output_tokens) / _MILLION


# ---- worst-case reservation ---------------------------------------------------------------

def max_input_rate(price: ModelPrice, cache_ttl: str | None) -> Decimal:
    """Highest per-million rate any input token could be billed at for this request.
    The provider default TTL is 30 minutes, so a request without an explicit TTL still
    reserves the 30-minute write rate."""
    if cache_ttl == "12h":
        if price.cache_write_12h_usd_per_million_tokens is None:
            raise PricingNotConfigured("12-hour caching requested but no 12-hour cache-write rate is configured")
        write = price.cache_write_12h_usd_per_million_tokens
    else:
        write = price.cache_write_30min_usd_per_million_tokens
    rates = [price.input_usd_per_million_tokens, price.cached_input_usd_per_million_tokens, write]
    return max(r for r in rates if r is not None)


def reservation_cost(price: ModelPrice, cache_ttl: str | None, max_input_tokens: int,
                     max_output_tokens: int) -> Decimal:
    return (max_input_rate(price, cache_ttl) * max_input_tokens
            + price.output_usd_per_million_tokens * max_output_tokens) / _MILLION


# ---- actual cost from reported usage ------------------------------------------------------

@dataclass(frozen=True)
class CostBreakdown:
    ordinary_input_tokens: int
    cached_tokens: int
    ttl_30m_tokens: int
    ttl_12h_tokens: int
    output_tokens: int
    ordinary_input_cost: Decimal
    cached_input_cost: Decimal
    cache_write_30m_cost: Decimal
    cache_write_12h_cost: Decimal
    output_cost: Decimal

    @property
    def total(self) -> Decimal:
        return (self.ordinary_input_cost + self.cached_input_cost + self.cache_write_30m_cost
                + self.cache_write_12h_cost + self.output_cost)


def compute_cost(price: ModelPrice, usage: Usage) -> CostBreakdown:
    """Exact Decimal cost of one response. Raises UsageUnavailable when the breakdown is
    missing (for a model with cache rates) or inconsistent.

    ordinary = input - cached - cache_write. Cache writes are billed per TTL component
    (30m / 12h) only; `cache_write_tokens` is used for validation, never billed on top."""
    rates = (price.cached_input_usd_per_million_tokens, price.cache_write_30min_usd_per_million_tokens,
             price.cache_write_12h_usd_per_million_tokens)
    if any(r is not None for r in rates) and (usage.cached_tokens is None or usage.cache_write_tokens is None):
        raise UsageUnavailable("provider usage lacks cached/cache-write token details")
    cached, write = usage.cached_tokens or 0, usage.cache_write_tokens or 0
    if write and (usage.ttl_30m_tokens is None or usage.ttl_12h_tokens is None):
        raise UsageUnavailable("cache-write tokens reported without a per-TTL breakdown")
    t30, t12 = usage.ttl_30m_tokens or 0, usage.ttl_12h_tokens or 0
    values = (usage.input_tokens, usage.output_tokens, cached, write, t30, t12)
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in values):
        raise UsageUnavailable("token counts must be non-negative integers")
    if t30 + t12 != write:
        raise UsageUnavailable(f"ttl_30m ({t30}) + ttl_12h ({t12}) != cache_write_tokens ({write})")
    if cached + write > usage.input_tokens:
        raise UsageUnavailable(f"cached ({cached}) + cache-write ({write}) exceed input tokens "
                               f"({usage.input_tokens})")
    for tokens, rate, name in ((cached, rates[0], "cached-input"), (t30, rates[1], "30-minute cache-write"),
                               (t12, rates[2], "12-hour cache-write")):
        if tokens and rate is None:
            raise UsageUnavailable(f"{tokens} {name} tokens reported but no {name} rate is configured")
    ordinary = usage.input_tokens - cached - write

    def cost(tokens: int, rate: Decimal | None) -> Decimal:
        return Decimal(0) if not tokens else rate * tokens / _MILLION

    return CostBreakdown(
        ordinary, cached, t30, t12, usage.output_tokens,
        cost(ordinary, price.input_usd_per_million_tokens), cost(cached, rates[0]),
        cost(t30, rates[1]), cost(t12, rates[2]),
        cost(usage.output_tokens, price.output_usd_per_million_tokens))


# ---- ledger -------------------------------------------------------------------------------

@dataclass(frozen=True)
class CostRecord:
    provider: str
    model: str
    status: str                      # "success" | "incomplete" (e.g. truncated) | "error"
    cache_hit: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: Decimal | None = None   # computed by us from tokens x configured prices
    provider_cost_usd: Decimal | None = None    # only if the provider itself reported a cost
    reserved_max_cost_usd: Decimal | None = None  # worst case checked before sending
    latency_s: float | None = None
    attempt: int = 0
    experiment_id: str | None = None
    puzzle_id: str | None = None
    repetition: int | None = None
    method: str | None = None
    seed: int | None = None
    prompt_version: str | None = None
    request_id: str | None = None    # context-aware cache key of the request
    sample_index: int | None = None
    # --- detailed usage, as reported by the provider (None = not reported)
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    ttl_30m_tokens: int | None = None
    ttl_12h_tokens: int | None = None
    reasoning_tokens: int | None = None
    # --- derived from the validated breakdown (None when unavailable)
    ordinary_input_tokens: int | None = None
    ordinary_input_cost_usd: Decimal | None = None
    cached_input_cost_usd: Decimal | None = None
    cache_write_30m_cost_usd: Decimal | None = None
    cache_write_12h_cost_usd: Decimal | None = None
    output_cost_usd: Decimal | None = None
    usage_breakdown_available: bool | None = None  # None for cache hits / errors
    usage_note: str | None = None                  # why usage is unavailable (for errors: the sanitized error)
    charge_basis: str | None = None  # provider_reported | estimated_from_usage | reserved_worst_case | cache_hit
    # --- failed requests only (None = not available); request_id above is our cache key
    http_status: int | None = None
    error_class: str | None = None   # SDK exception class name
    error_type: str | None = None
    error_code: str | None = None
    error_param: str | None = None
    provider_request_id: str | None = None  # the provider's x-request-id
    timestamp: str = ""

    @property
    def charge(self) -> Decimal:
        """Amount counted against the budget: reported cost, else estimate, else the
        reserved worst case (conservative for failed attempts or unusable usage)."""
        for v in (self.provider_cost_usd, self.estimated_cost_usd, self.reserved_max_cost_usd):
            if v is not None:
                return v
        return Decimal(0)

    def to_json(self) -> str:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        for k in _DEC_FIELDS:
            d[k] = None if d[k] is None else str(d[k])
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "CostRecord":
        d = json.loads(line)
        for k in _DEC_FIELDS:
            if d.get(k) is not None:
                d[k] = Decimal(d[k])
        return cls(**d)


class CostTracker:
    """In-memory records, mirrored to a JSONL file when `path` is given (survives restarts)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[CostRecord] = []
        if self.path and self.path.exists():
            self.records = [CostRecord.from_json(l) for l in
                            self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def record(self, rec: CostRecord) -> CostRecord:
        if not rec.timestamp:
            rec = CostRecord(**{**{f.name: getattr(rec, f.name) for f in fields(rec)},
                                "timestamp": datetime.now(timezone.utc).isoformat()})
        self.records.append(rec)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(rec.to_json() + "\n")
        return rec

    def charged_by(self, *keys: str) -> dict[tuple, Decimal]:
        """Budget charge grouped by record fields, e.g. charged_by("method", "repetition")."""
        out: dict[tuple, Decimal] = {}
        for r in self.records:
            if not r.cache_hit:
                k = tuple(getattr(r, key) for key in keys)
                out[k] = out.get(k, Decimal(0)) + r.charge
        return out

    def total_charged(self) -> Decimal:
        return sum((r.charge for r in self.records if not r.cache_hit), Decimal(0))
