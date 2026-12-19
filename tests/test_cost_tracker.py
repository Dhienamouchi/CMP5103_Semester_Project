from decimal import Decimal

import pytest

from tot_game24.api.cost_tracker import CostRecord, CostTracker, PricingNotConfigured, estimate_cost
from tot_game24.api.schemas import CallContext, LLMResponse, Usage
from tot_game24.api.client import RequestTooLarge
from tot_game24.config import PricingConfig

from conftest import CTX, OK


def test_cost_calculation(pricing):
    # 1000 in * $10/M + 500 out * $20/M = 0.01 + 0.01
    assert estimate_cost(pricing, "prov", "model-a", 1000, 500) == Decimal("0.02")


def test_missing_pricing_raises(pricing):
    with pytest.raises(PricingNotConfigured):
        estimate_cost(pricing, "prov", "unknown", 1, 1)
    with pytest.raises(PricingNotConfigured):
        estimate_cost(PricingConfig(1, "USD", ()), "prov", "model-a", 1, 1)


def test_missing_pricing_blocks_request_before_sending(build, req, api_cfg):
    client = build([OK()])
    with pytest.raises(PricingNotConfigured):
        client.complete(req(model="no-price"), CTX)
    assert client.calls == 0 and client.tracker.records == []


def test_record_fields_and_persistence(build, req, tmp_path):
    p = tmp_path / "ledger.jsonl"
    client = build([LLMResponse("x", "stop", Usage(1000, 500, "0.5"))], tracker_path=p)
    client.complete(req(), CallContext("exp1", "puzzle_0001", 3, "cot", 9, "v2"))
    r = client.tracker.records[0]
    assert (r.provider, r.model, r.input_tokens, r.output_tokens) == ("prov", "model-a", 1000, 500)
    assert r.estimated_cost_usd == Decimal("0.02") and r.provider_cost_usd == Decimal("0.5")
    assert (r.experiment_id, r.puzzle_id, r.repetition, r.cache_hit) == ("exp1", "puzzle_0001", 3, False)
    assert (r.method, r.seed, r.prompt_version) == ("cot", 9, "v2")
    assert r.timestamp and r.latency_s is not None
    assert CostTracker(p).records == client.tracker.records   # round-trips from disk


def test_unreported_usage_is_not_invented(build, req):
    client = build([LLMResponse("x", "stop", None)])
    client.complete(req(), CTX)
    r = client.tracker.records[0]
    assert r.input_tokens is None and r.output_tokens is None and r.estimated_cost_usd is None
    assert r.charge == r.reserved_max_cost_usd > 0     # budget charged conservatively


def test_oversized_prompt_rejected(build, req):
    client = build([OK()])
    with pytest.raises(RequestTooLarge):
        client.complete(req(content="a" * 5000), CTX)
    assert client.calls == 0


def test_incomplete_with_usage_is_not_success_or_cached(build, req):
    client = build([LLMResponse("part", "length", Usage(1000, 100))])
    assert client.complete(req(), CTX).text == "part"
    r = client.tracker.records[0]
    assert r.status == "incomplete" and (r.input_tokens, r.output_tokens) == (1000, 100)
    assert r.charge == Decimal("0.012")
    assert client.cache.get(req(), CTX) is None and client.guard.spent() == Decimal("0.012")


def test_incomplete_without_usage_charges_reservation(build, req):
    client = build([LLMResponse("part", "length", None)])
    client.complete(req(), CTX)
    r = client.tracker.records[0]
    assert r.status == "incomplete" and r.input_tokens is None and r.estimated_cost_usd is None
    assert r.charge == r.reserved_max_cost_usd == Decimal("0.02512")
    assert client.guard.spent() == Decimal("0.02512") and client.cache.get(req(), CTX) is None


def test_context_fields_and_request_id_recorded(build, req):
    from tot_game24.api.cache import cache_key
    client = build([OK()])
    ctx = CallContext("e", "puzzle_0001", 1, "cot_sc", 42, "v3")
    client.complete(req(sample_index=2), ctx)
    r = client.tracker.records[0]
    assert (r.method, r.seed, r.prompt_version, r.sample_index) == ("cot_sc", 42, "v3", 2)
    assert r.request_id == cache_key(req(sample_index=2), ctx)


def test_records_distinguish_method_and_seed(build, req):
    client = build([OK(), OK(), OK()])
    client.complete(req(content="a"), CallContext("e", "puzzle_0001", 0, "io", 1, "v"))
    client.complete(req(content="b"), CallContext("e", "puzzle_0001", 0, "cot", 1, "v"))
    client.complete(req(content="c"), CallContext("e", "puzzle_0001", 0, "cot", 2, "v"))
    by = client.tracker.charged_by("method", "seed")
    assert set(by) == {("io", 1), ("cot", 1), ("cot", 2)}
    assert sum(by.values()) == client.tracker.total_charged()
    assert set(client.tracker.charged_by("puzzle_id", "repetition", "experiment_id")) == {
        ("puzzle_0001", 0, "e")}
