"""Decimal cost calculation, prompt-cache categories and budget reservation (pure, offline)."""
import dataclasses
from decimal import Decimal as D

import pytest

from conftest import make_request
from tot_game24.api.budget_guard import max_request_cost
from tot_game24.api.cost_tracker import PricingNotConfigured, UsageUnavailable, compute_cost
from tot_game24.api.schemas import Usage
from tot_game24.config import ModelPrice, PricingConfig

# Standard rates: input 0.10, cached 0.01, 30m write 0.125, 12h write 0.25, output 0.50 (per million)
LUNA = ModelPrice("prov", "model-a", D("0.10"), D("0.50"), "t", "t", D("0.01"), D("0.125"), D("0.25"))
PLAIN = ModelPrice("prov", "model-a", D("0.10"), D("0.50"), "t", "t")   # no cache rates configured


def u(i, o=0, cached=0, write=0, t30=0, t12=0, **kw):
    return Usage(i, o, cached_tokens=cached, cache_write_tokens=write, ttl_30m_tokens=t30,
                 ttl_12h_tokens=t12, **kw)


def test_ordinary_input_only():
    b = compute_cost(LUNA, u(1000))
    assert (b.ordinary_input_tokens, b.ordinary_input_cost, b.total) == (1000, D("0.0001"), D("0.0001"))


def test_cached_input():
    b = compute_cost(LUNA, u(1000, cached=400))
    assert b.ordinary_input_tokens == 600
    assert (b.ordinary_input_cost, b.cached_input_cost) == (D("0.00006"), D("0.000004"))
    assert b.total == D("0.000064")


def test_30_minute_cache_writes():
    b = compute_cost(LUNA, u(1000, write=300, t30=300))
    assert b.ordinary_input_tokens == 700
    assert (b.cache_write_30m_cost, b.cache_write_12h_cost) == (D("0.0000375"), 0)
    assert b.total == D("0.0001075")


def test_12_hour_cache_writes_calculation_only():
    b = compute_cost(LUNA, u(1000, write=200, t12=200))
    assert b.ordinary_input_tokens == 800 and b.cache_write_12h_cost == D("0.00005")
    assert b.total == D("0.00013")


def test_mixed_categories_and_writes_not_double_counted():
    b = compute_cost(LUNA, u(10000, 1000, cached=4000, write=2000, t30=1500, t12=500))
    assert b.ordinary_input_tokens == 4000
    assert (b.ordinary_input_cost, b.cached_input_cost, b.cache_write_30m_cost,
            b.cache_write_12h_cost, b.output_cost) == (
        D("0.0004"), D("0.00004"), D("0.0001875"), D("0.000125"), D("0.0005"))
    assert b.total == D("0.0012525")


def test_output_cost_and_reasoning_not_billed_separately():
    b = compute_cost(LUNA, u(0, 2_000_000, reasoning_tokens=1_500_000))
    assert b.output_cost == D("1.0") and b.total == D("1.0")


def test_generic_provider_without_cache_rates_needs_no_details():
    b = compute_cost(PLAIN, Usage(1000, 200))
    assert b.total == D("0.0002")        # 1000*0.10/1e6 + 200*0.50/1e6


@pytest.mark.parametrize("usage", [
    Usage(1000, 10),                                                   # details absent (cache rates exist)
    Usage(1000, 10, cached_tokens=0),                                  # write count absent
    Usage(1000, 10, cached_tokens=0, cache_write_tokens=5),            # writes without per-TTL split
    u(1000, cached=-1),                                                # negative
    u(-5),
    u(1000, 10, cached=700, write=400, t30=400),                       # cached + write > input
    u(1000, write=300, t30=100, t12=100),                              # ttl split != write total
    u(1000, write=0, t30=10),                                          # ttl tokens without writes
])
def test_missing_or_inconsistent_usage_raises(usage):
    with pytest.raises(UsageUnavailable):
        compute_cost(LUNA, usage)


def test_tokens_without_configured_rate_raise():
    with pytest.raises(UsageUnavailable, match="no 12-hour"):
        compute_cost(dataclasses.replace(LUNA, cache_write_12h_usd_per_million_tokens=None),
                     u(1000, write=100, t12=100))
    with pytest.raises(UsageUnavailable, match="cached-input"):
        compute_cost(PLAIN, Usage(1000, 1, cached_tokens=100, cache_write_tokens=0))


# --- budget reservation ----------------------------------------------------------------------

def pricing(price):
    return PricingConfig(3, "USD", (price,))


def reserve(price, **params):
    return max_request_cost(pricing(price), make_request(params=params), 2000)  # 256 max output


def test_reservation_uses_highest_input_rate_30m():
    # 2000 * 0.125 (30m write > ordinary 0.10) + 256 * 0.50, per million
    assert reserve(LUNA, prompt_cache_ttl="30m") == D("0.000378")


def test_reservation_defaults_to_30m_write_rate_when_ttl_unspecified():
    assert reserve(LUNA) == reserve(LUNA, prompt_cache_ttl="30m")


def test_reservation_follows_changed_cache_settings():
    assert reserve(LUNA, prompt_cache_ttl="12h") == D("0.000628")          # 2000 * 0.25 + 256 * 0.50
    with pytest.raises(PricingNotConfigured):
        reserve(dataclasses.replace(LUNA, cache_write_12h_usd_per_million_tokens=None), prompt_cache_ttl="12h")


def test_reservation_uses_ordinary_rate_when_it_is_highest():
    pricey = dataclasses.replace(LUNA, input_usd_per_million_tokens=D("0.30"))
    assert reserve(pricey, prompt_cache_ttl="30m") == D("0.000728")        # 2000 * 0.30 + 256 * 0.50


def test_reservation_without_cache_rates_unchanged():
    assert reserve(PLAIN) == D("0.000328")                                  # 2000 * 0.10 + 256 * 0.50
