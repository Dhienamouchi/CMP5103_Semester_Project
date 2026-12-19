"""Offline tests for the OpenAI adapter: the SDK is replaced by a scripted fake."""
import dataclasses
import shutil
from decimal import Decimal
from types import SimpleNamespace as NS

import httpx2
import openai
import pytest
import yaml

from conftest import ROOT
from tot_game24.api.budget_guard import BudgetExceeded, BudgetGuard
from tot_game24.api.cache import ResponseCache
from tot_game24.api.client import request_from_config
from tot_game24.api.cost_tracker import CostTracker
from tot_game24.api.openai_adapter import MissingApiKey, OpenAIClient, load_api_key
from tot_game24.api.schemas import CallContext, ChatMessage, ContextError, ProviderError
from tot_game24.config import load_api_config, load_pricing_config

FAKE_KEY = "sk-test-FAKEKEY-do-not-use"
CTX = CallContext("e", "puzzle_0001", 0, "io", 1, "v1")
REQ = httpx2.Request("POST", "https://api.openai.com/v1/responses")


class FakeSDK:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.responses = NS(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def usage_obj(i=100, o=50, reasoning=30, cached=0, write=0, t30=0, t12=0, details=True):
    """Shape of the SDK's ResponseUsage; details=False omits input_tokens_details entirely."""
    d = dict(input_tokens=i, output_tokens=o, output_tokens_details=NS(reasoning_tokens=reasoning))
    if details:
        d["input_tokens_details"] = NS(cached_tokens=cached, cache_write_tokens=write,
                                       cache_write_tokens_details=NS(ttl_30m_tokens=t30, ttl_12h_tokens=t12))
    return NS(**d)


def resp(text="OK", status="completed", i=100, o=50, reasoning=30, reason=None, usage=True, error=None, **kw):
    u = usage_obj(i, o, reasoning, **kw) if usage else None
    inc = NS(reason=reason) if reason else None
    return NS(id="resp_1", status=status, output_text=text, usage=u, incomplete_details=inc, error=error)


def api_error(cls, status, body=None, msg=f"Incorrect API key provided: {FAKE_KEY}"):
    return cls(msg, response=httpx2.Response(status, request=REQ), body=body)


@pytest.fixture
def cfg():
    return load_api_config(ROOT / "configs" / "api.yaml")


@pytest.fixture
def make(tmp_path, cfg):
    def _make(script, threshold=None, **kw):
        sdk = FakeSDK(script)
        tracker = CostTracker(tmp_path / "ledger.jsonl")
        guard = BudgetGuard(tracker, threshold or cfg.safety_threshold_usd, cfg.max_budget_usd)
        pricing = load_pricing_config(ROOT / "configs" / "pricing.yaml")
        client = OpenAIClient(dataclasses.replace(cfg, **kw) if kw else cfg, pricing,
                              ResponseCache(tmp_path / "cache"), tracker, guard,
                              sdk_client=sdk, sleep=lambda s: None)
        return client, sdk
    return _make


@pytest.fixture
def request_(cfg):
    return lambda text="hi", **kw: request_from_config(cfg, (ChatMessage("user", text),), **kw)


# --- success & usage -------------------------------------------------------------------------

def test_success_request_shape_and_usage(make, request_):
    client, sdk = make([resp("OK", i=100, o=50, reasoning=30)])
    out = client.complete(request_("hello"), CTX)
    assert out.text == "OK" and out.finish_reason == "stop" and out.raw["reasoning_tokens"] == 30
    kw = sdk.calls[0]
    assert kw["model"] == "gpt-6-luna" and kw["reasoning"] == {"effort": "medium"}
    assert kw["input"] == [{"role": "user", "content": "hello"}] and kw["store"] is False
    assert kw["max_output_tokens"] == 2048 and "temperature" not in kw
    assert kw["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
    r = client.tracker.records[0]
    assert (r.input_tokens, r.output_tokens, r.status, r.provider) == (100, 50, "success", "openai")
    assert r.estimated_cost_usd == Decimal("0.000035")      # 100*0.10/1e6 + 50*0.50/1e6
    assert (r.method, r.seed, r.prompt_version, r.puzzle_id) == ("io", 1, "v1", "puzzle_0001")
    assert client.guard.spent() == Decimal("0.000035")


def test_temperature_sent_when_no_reasoning_effort(make, request_):
    client, sdk = make([resp()], reasoning_effort=None)
    client.complete(dataclasses.replace(request_(), params={}), CTX)
    assert sdk.calls[0]["temperature"] == 0.0 and "reasoning" not in sdk.calls[0]
    assert "prompt_cache_options" not in sdk.calls[0]      # no TTL in params => option not sent


def test_cache_hit_and_effort_in_key(make, request_):
    client, sdk = make([resp("A"), resp("B")])
    assert client.complete(request_(), CTX).text == "A"
    assert client.complete(request_(), CTX).text == "A" and len(sdk.calls) == 1
    other = dataclasses.replace(request_(), params={"reasoning_effort": "high"})
    assert client.complete(other, CTX).text == "B" and len(sdk.calls) == 2


def test_different_seed_not_served_from_cache(make, request_):
    client, sdk = make([resp("A"), resp("B")])
    client.complete(request_(), CTX)
    client.complete(request_(), dataclasses.replace(CTX, repetition=1, seed=2))
    assert len(sdk.calls) == 2


# --- incomplete / empty ----------------------------------------------------------------------

def test_incomplete_with_usage(make, request_):
    client, sdk = make([resp("par", status="incomplete", reason="max_output_tokens", i=100, o=2048)])
    out = client.complete(request_(), CTX)
    r = client.tracker.records[0]
    assert out.finish_reason == "length" and r.status == "incomplete" and r.output_tokens == 2048
    assert r.charge == Decimal("0.00103400") and client.cache.get(request_(), CTX) is None


def test_incomplete_without_usage_charges_reservation(make, request_):
    client, _ = make([resp("", status="incomplete", reason="content_filter", usage=False)])
    out = client.complete(request_(), CTX)
    r = client.tracker.records[0]
    assert out.finish_reason == "incomplete:content_filter" and r.status == "incomplete"
    assert r.input_tokens is None and r.charge == r.reserved_max_cost_usd > 0


def test_empty_completed_text_not_cached(make, request_):
    client, _ = make([resp("  ")])
    assert client.complete(request_(), CTX).finish_reason == "empty"
    assert client.tracker.records[0].status == "incomplete"
    assert client.cache.get(request_(), CTX) is None


# --- errors ----------------------------------------------------------------------------------

def test_retryable_error_then_success_accounts_every_attempt(make, request_):
    client, sdk = make([openai.APIConnectionError(request=REQ), api_error(openai.RateLimitError, 429, {"code": "rate_limit"}),
                        resp()])
    assert client.complete(request_(), CTX).text == "OK" and len(sdk.calls) == 3
    assert [r.status for r in client.tracker.records] == ["error", "error", "success"]
    worst = client.tracker.records[0].reserved_max_cost_usd
    assert client.guard.spent() == 2 * worst + Decimal("0.000035")


def test_auth_error_not_retried_and_key_not_leaked(make, request_):
    client, sdk = make([api_error(openai.AuthenticationError, 401, {"code": "invalid_api_key"}), resp()])
    with pytest.raises(ProviderError) as e:
        client.complete(request_(), CTX)
    assert len(sdk.calls) == 1 and not e.value.retryable
    assert FAKE_KEY not in str(e.value) and FAKE_KEY not in repr(e.value.__cause__ or "")
    assert "AuthenticationError" in str(e.value) and "401" in str(e.value)
    assert FAKE_KEY not in (client.tracker.path.read_text(encoding="utf-8"))


def test_insufficient_quota_not_retried(make, request_):
    client, sdk = make([api_error(openai.RateLimitError, 429, {"code": "insufficient_quota"}), resp()])
    with pytest.raises(ProviderError):
        client.complete(request_(), CTX)
    assert len(sdk.calls) == 1


def test_server_error_retried_until_exhausted(make, request_):
    client, sdk = make([api_error(openai.InternalServerError, 500)] * 3)
    with pytest.raises(ProviderError):
        client.complete(request_(), CTX)
    assert len(sdk.calls) == 3 and client.cache.get(request_(), CTX) is None


def test_failed_status_is_error(make, request_):
    client, sdk = make([resp(status="failed", error=NS(code="server_error"))] * 3)
    with pytest.raises(ProviderError, match="failed"):
        client.complete(request_(), CTX)
    assert [r.status for r in client.tracker.records] == ["error"] * 3


# --- preserved safeguards -------------------------------------------------------------------

def test_context_required_before_sdk_call(make, request_):
    client, sdk = make([resp()])
    with pytest.raises(ContextError):
        client.complete(request_(), dataclasses.replace(CTX, seed=None))
    assert sdk.calls == []


def test_budget_blocks_before_sdk_call(make, request_):
    client, sdk = make([resp()], threshold=Decimal("0.0001"))
    with pytest.raises(BudgetExceeded):
        client.complete(request_(), CTX)
    assert sdk.calls == []


def test_unpriced_model_blocked_before_sdk_call(make, request_):
    from tot_game24.api.cost_tracker import PricingNotConfigured
    client, sdk = make([resp()])
    with pytest.raises(PricingNotConfigured):
        client.complete(dataclasses.replace(request_(), model="other-model"), CTX)
    assert sdk.calls == [] and client.tracker.records == []


def test_request_for_other_endpoint_rejected(make, request_):
    client, sdk = make([resp()])
    with pytest.raises(ValueError, match="configured"):
        client.complete(dataclasses.replace(request_(), base_url="https://elsewhere.example/v1"), CTX)
    assert sdk.calls == []


# --- API key handling ----------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_key_from_env_file_and_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"OPENAI_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    assert load_api_key(env) == FAKE_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert load_api_key(env) == "sk-from-env"


@pytest.mark.parametrize("content", [None, "OPENAI_API_KEY=\n", "OPENAI_API_KEY=your-api-key-here\n"])
def test_missing_or_placeholder_key(tmp_path, content):
    env = tmp_path / ".env"
    if content is not None:
        env.write_text(content, encoding="utf-8")
    with pytest.raises(MissingApiKey) as e:
        load_api_key(env)
    assert FAKE_KEY not in str(e.value)


def test_sdk_client_built_without_network(monkeypatch, cfg, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    tracker = CostTracker()
    c = OpenAIClient(cfg, load_pricing_config(ROOT / "configs" / "pricing.yaml"),
                     ResponseCache(tmp_path), tracker, BudgetGuard(tracker, Decimal(8), Decimal(10)))
    assert FAKE_KEY not in repr(c) and c._sdk.max_retries == 0


# --- smoke test ----------------------------------------------------------------------------

@pytest.fixture
def smoke_cfgs(tmp_path):
    d = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", d)
    e = yaml.safe_load((d / "experiment.yaml").read_text())
    e["cache_dir"], e["cost_log_path"] = str(tmp_path / "cache"), str(tmp_path / "ledger.jsonl")
    (d / "experiment.yaml").write_text(yaml.safe_dump(e))
    return d


def test_smoke_runs_through_full_stack(smoke_cfgs, capsys, monkeypatch, tmp_path):
    from tot_game24.api.smoke import run_smoke_test
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    sdk = FakeSDK([resp("OK", i=20, o=40)])
    assert run_smoke_test(smoke_cfgs, sdk_client=sdk) == 0
    out = capsys.readouterr().out
    assert "cache_hit=False" in out and FAKE_KEY not in out and len(sdk.calls) == 1
    assert sdk.calls[0]["max_output_tokens"] == 512
    rec = CostTracker(tmp_path / "ledger.jsonl").records[0]
    assert (rec.experiment_id, rec.method, rec.prompt_version) == ("smoke-test", "smoke", "smoke-v1")
    assert (rec.input_tokens, rec.output_tokens) == (20, 40)
    assert run_smoke_test(smoke_cfgs, sdk_client=sdk) == 0 and len(sdk.calls) == 1   # cached rerun
    assert "cache_hit=True" in capsys.readouterr().out


def test_smoke_cli_requires_confirmation(monkeypatch, capsys):
    from tot_game24 import cli
    monkeypatch.setattr(openai, "OpenAI", lambda **k: pytest.fail("SDK client must not be built"))
    assert cli.main(["smoke-openai"]) == 2
    assert "Nothing was sent" in capsys.readouterr().err


def test_smoke_cli_missing_key_message(monkeypatch, capsys, tmp_path):
    from tot_game24 import cli
    monkeypatch.chdir(tmp_path)          # no .env here
    assert cli.main(["smoke-openai", "--confirm", "--config-dir", str(ROOT / "configs")]) == 1
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err


# --- prompt-cache usage, cost breakdown, ledger ---------------------------------------------

def test_detailed_usage_parsed_and_costed(make, request_, tmp_path):
    client, _ = make([resp(i=10000, o=1000, reasoning=700, cached=4000, write=2000, t30=1500, t12=500)])
    out = client.complete(request_(), CTX)
    assert (out.usage.cached_tokens, out.usage.cache_write_tokens, out.usage.ttl_30m_tokens,
            out.usage.ttl_12h_tokens, out.usage.reasoning_tokens) == (4000, 2000, 1500, 500, 700)
    r = client.tracker.records[0]
    assert r.estimated_cost_usd == Decimal("0.0012525") and r.provider_cost_usd is None
    assert r.charge_basis == "estimated_from_usage" and r.usage_breakdown_available is True
    assert (r.ordinary_input_tokens, r.cached_tokens, r.cache_write_tokens) == (4000, 4000, 2000)
    assert (r.ordinary_input_cost_usd, r.cached_input_cost_usd, r.cache_write_30m_cost_usd,
            r.cache_write_12h_cost_usd, r.output_cost_usd) == (
        Decimal("0.0004"), Decimal("0.00004"), Decimal("0.0001875"), Decimal("0.000125"), Decimal("0.0005"))
    assert (r.input_tokens, r.output_tokens, r.reasoning_tokens) == (10000, 1000, 700)  # totals kept
    assert CostTracker(tmp_path / "ledger.jsonl").records == client.tracker.records     # JSONL round trip
    assert client.guard.spent() == Decimal("0.0012525")


def test_missing_usage_details_charges_reservation_and_says_so(make, request_):
    client, _ = make([resp(details=False, i=100, o=50)])
    client.complete(request_(), CTX)
    r = client.tracker.records[0]
    assert r.status == "success" and (r.input_tokens, r.output_tokens) == (100, 50)
    assert r.cached_tokens is None and r.cache_write_tokens is None          # not invented as 0
    assert r.usage_breakdown_available is False and "details" in r.usage_note
    assert r.estimated_cost_usd is None and r.charge_basis == "reserved_worst_case"
    assert r.charge == r.reserved_max_cost_usd == Decimal("0.001274")        # 2000*0.125 + 2048*0.50, /1e6


def test_inconsistent_usage_charges_reservation(make, request_):
    client, _ = make([resp(i=100, cached=90, write=50, t30=50)])
    client.complete(request_(), CTX)
    r = client.tracker.records[0]
    assert r.usage_breakdown_available is False and "exceed input" in r.usage_note
    assert r.charge == r.reserved_max_cost_usd and r.estimated_cost_usd is None


def test_incomplete_response_with_cache_details_is_costed(make, request_):
    client, _ = make([resp("part", status="incomplete", reason="max_output_tokens", i=1000, o=2048,
                           cached=500)])
    client.complete(request_(), CTX)
    r = client.tracker.records[0]
    assert r.status == "incomplete" and r.cached_input_cost_usd == Decimal("0.000005")
    assert r.charge == Decimal("0.00005") + Decimal("0.000005") + Decimal("0.001024")


def test_reservation_at_write_rate_blocks_before_sdk_call(make, request_):
    # Reservation at the ordinary input rate would be 0.001224 (passes 0.00125);
    # the 30m cache-write rate gives 0.001274, which must be blocked.
    client, sdk = make([resp()], threshold=Decimal("0.00125"))
    with pytest.raises(BudgetExceeded):
        client.complete(request_(), CTX)
    assert sdk.calls == []


def test_cache_option_sent_and_part_of_cache_identity(make, request_):
    client, sdk = make([resp("A"), resp("B")])
    client.complete(request_(), CTX)
    assert sdk.calls[0]["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
    other = dataclasses.replace(request_(), params={**request_().params, "prompt_cache_ttl": "12h"})
    assert client.complete(other, CTX).text == "B"                           # different TTL => cache miss
    assert sdk.calls[1]["prompt_cache_options"] == {"mode": "implicit", "ttl": "12h"}


def test_unsupported_ttl_rejected(make, request_):
    client, sdk = make([resp()])
    bad = dataclasses.replace(request_(), params={**request_().params, "prompt_cache_ttl": "1h"})
    with pytest.raises(ValueError, match="prompt_cache_ttl"):
        client.complete(bad, CTX)
    assert sdk.calls == []


def test_usage_fields_missing_in_response_stay_none():
    from tot_game24.api.openai_adapter import _parse_usage
    u = _parse_usage(NS(input_tokens=5, output_tokens=7))
    assert (u.cached_tokens, u.cache_write_tokens, u.ttl_30m_tokens, u.ttl_12h_tokens,
            u.reasoning_tokens) == (None,) * 5
    u = _parse_usage(NS(input_tokens=5, output_tokens=7, input_tokens_details=NS(cached_tokens=2, cache_write_tokens=0,
                                                                                   cache_write_tokens_details=None)))
    assert (u.cached_tokens, u.cache_write_tokens, u.ttl_30m_tokens) == (2, 0, None)


# --- error diagnostics -----------------------------------------------------------------------

def bad_request(cls=openai.BadRequestError, status=400):
    body = {"code": "invalid_response", "type": "invalid_request_error", "param": "input",
            "message": f"Could not finish. Key {FAKE_KEY} and Authorization: Bearer abc.def"}
    return cls("raw", response=httpx2.Response(status, request=REQ, headers={"x-request-id": "req_123"}),
               body=body)


def test_bad_request_is_diagnosable_redacted_and_not_retried(make, request_):
    client, sdk = make([bad_request()])
    with pytest.raises(ProviderError) as info:
        client.complete(request_(), CTX)
    text = str(info.value)
    for part in ("HTTP 400", "[invalid_response]", "type=invalid_request_error", "param=input",
                 "request_id=req_123", "Could not finish"):
        assert part in text
    assert "sk-" not in text and FAKE_KEY not in text and "abc.def" not in text
    assert info.value.retryable is False and len(sdk.calls) == 1
    (record,) = client.tracker.records
    assert record.status == "error" and record.usage_note == text
    assert CostTracker(client.tracker.path).records[0].usage_note == text  # read back from disk
    assert record.reserved_max_cost_usd is not None and record.estimated_cost_usd is None


def test_authentication_message_is_never_kept(make, request_):
    client, _ = make([bad_request(openai.AuthenticationError, 401)])
    with pytest.raises(ProviderError) as info:
        client.complete(request_(), CTX)
    assert "Could not finish" not in str(info.value) and "sk-" not in str(info.value)


@pytest.mark.parametrize("limit, calls", [("requests per day (RPD)", 1), ("requests per min (RPM)", 3)])
def test_rate_limit_message_redacted_and_daily_quota_not_retried(make, request_, limit, calls):
    body = {"message": f"Rate limit reached in organization org-SECRET123 on {limit}: Limit 50."}
    err = openai.RateLimitError("raw", response=httpx2.Response(429, request=REQ), body=body)
    client, sdk = make([err, err, err])
    with pytest.raises(ProviderError) as info:
        client.complete(request_(), CTX)
    assert limit in str(info.value) and "SECRET123" not in str(info.value) and len(sdk.calls) == calls


# --- structured error fields -----------------------------------------------------------------

ERROR_FIELDS = ("http_status", "error_class", "error_type", "error_code", "error_param",
                "provider_request_id")


def error_fields(record):
    return tuple(getattr(record, name) for name in ERROR_FIELDS)


def test_error_fields_recorded_and_survive_reload(make, request_):
    client, _ = make([bad_request()])
    with pytest.raises(ProviderError):
        client.complete(request_(), CTX)
    (record,) = client.tracker.records
    assert error_fields(record) == (400, "BadRequestError", "invalid_request_error", "invalid_response",
                                    "input", "req_123")
    assert record.charge_basis == "reserved_worst_case" and record.charge == record.reserved_max_cost_usd
    assert record.request_id != record.provider_request_id  # cache key vs the provider's ID
    assert CostTracker(client.tracker.path).records == [record]


def test_error_fields_are_redacted(make, request_):
    body = {name: f"{FAKE_KEY} proj_SECRET" for name in ("code", "type", "param", "message")}
    err = openai.BadRequestError("raw", body=body, response=httpx2.Response(
        400, request=REQ, headers={"x-request-id": "org-SECRET"}))
    client, _ = make([err])
    with pytest.raises(ProviderError) as info:
        client.complete(request_(), CTX)
    stored = client.tracker.path.read_text(encoding="utf-8") + str(info.value)
    assert "[redacted]" in stored and "SECRET" not in stored and FAKE_KEY not in stored


def test_connection_error_has_no_http_fields(make, request_):
    client, _ = make([openai.APIConnectionError(request=REQ)] * 3)
    with pytest.raises(ProviderError):
        client.complete(request_(), CTX)
    for record in client.tracker.records:
        assert error_fields(record) == (None, "APIConnectionError", None, None, None, None)
        assert record.usage_note and record.charge_basis == "reserved_worst_case"


def test_failed_status_keeps_available_details(make, request_):
    failed = resp(status="failed", error=NS(
        code="server_error", message=f"Boom for {FAKE_KEY}, Bearer abc.def"))
    failed._request_id = "req_9"
    client, _ = make([failed] * 3)
    with pytest.raises(ProviderError):
        client.complete(request_(), CTX)
    record = client.tracker.records[0]
    assert error_fields(record) == (None, None, None, "server_error", None, "req_9")
    for part in ("[server_error]", "response_id=resp_1", "request_id=req_9", "Boom"):
        assert part in record.usage_note
    assert FAKE_KEY not in record.usage_note and "abc.def" not in record.usage_note
    assert record.charge_basis == "reserved_worst_case"


def test_failed_status_without_error_object(make, request_):
    client, _ = make([resp(status="cancelled")])
    with pytest.raises(ProviderError, match=r"'cancelled' \[unknown\]"):
        client.complete(request_(), CTX)
    (record,) = client.tracker.records
    assert record.error_code is None and record.provider_request_id is None


def test_old_ledger_lines_still_load(tmp_path):
    """The committed ledger predates the error fields; io-pilot-01 must read back unchanged."""
    ledger = tmp_path / "ledger.jsonl"
    shutil.copy(ROOT / "results" / "data" / "cost_log.jsonl", ledger)
    old = [r for r in CostTracker(ledger).records if r.experiment_id == "io-pilot-01"]
    failed = next(r for r in old if r.status == "error")
    assert failed.puzzle_id == "puzzle_0015" and failed.usage_note is None and failed.charge_basis is None
    assert error_fields(failed) == (None,) * 6 and failed.charge == Decimal("0.000314")


def test_configured_key_is_redacted_even_without_a_known_prefix(make, request_):
    secret = "plainsecret123"
    body = {"code": secret, "message": f"bad value {secret}"}
    client, sdk = make([openai.BadRequestError("raw", body=body,
                                               response=httpx2.Response(400, request=REQ))])
    sdk.api_key = secret
    with pytest.raises(ProviderError) as info:
        client.complete(request_(), CTX)
    assert secret not in str(info.value) + client.tracker.path.read_text(encoding="utf-8")
