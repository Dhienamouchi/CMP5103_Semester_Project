from decimal import Decimal

import pytest

from tot_game24.api.budget_guard import BudgetExceeded, BudgetGuard, max_request_cost
from tot_game24.api.cost_tracker import CostTracker
from tot_game24.api.schemas import ProviderError
from tot_game24.config import ConfigError

from conftest import CTX, FAIL, OK

# worst case per request: 2000 in * $10/M + 256 out * $20/M = 0.02512


def test_worst_case_estimate(pricing, req):
    assert max_request_cost(pricing, req(), 2000) == Decimal("0.02512")


def test_threshold_validation():
    t = CostTracker()
    with pytest.raises(ConfigError):
        BudgetGuard(t, Decimal(11), Decimal(11))
    with pytest.raises(ConfigError):
        BudgetGuard(t, Decimal(9), Decimal(5))
    with pytest.raises(ConfigError):
        BudgetGuard(t, Decimal(0))
    BudgetGuard(t, Decimal("0.5"))


def test_blocks_when_threshold_would_be_exceeded(build, req):
    client = build([OK("a", 1000, 100), OK("b")], threshold=Decimal("0.03"))
    client.complete(req(content="one"), CTX)            # actual cost 0.012
    with pytest.raises(BudgetExceeded) as e:
        client.complete(req(content="two"), CTX)        # 0.012 + 0.02512 > 0.03
    assert "safety threshold" in str(e.value) and client.calls == 1


def test_allows_exactly_at_threshold(build, req):
    client = build([OK("a")], threshold=Decimal("0.02512"))
    assert client.complete(req(), CTX).text == "a"


def test_reconciles_actual_usage(build, req):
    client = build([OK("a", 1000, 100)])
    client.complete(req(), CTX)
    assert client.guard.spent() == Decimal("0.012")   # actual, not the 0.02512 reservation


def test_cache_hits_cost_nothing(build, req):
    client = build([OK("a", 1000, 100)])
    client.complete(req(), CTX); client.complete(req(), CTX)
    assert client.guard.spent() == Decimal("0.012")


def test_retries_are_accounted(build, req):
    client = build([FAIL(), FAIL(), OK("a", 1000, 100)])
    assert client.complete(req(), CTX).text == "a"
    assert client.calls == 3
    # two failed attempts at worst case + final actual
    assert client.guard.spent() == 2 * Decimal("0.02512") + Decimal("0.012")
    assert [r.attempt for r in client.tracker.records] == [0, 1, 2]


def test_budget_blocks_a_retry(build, req):
    client = build([FAIL(), OK()], threshold=Decimal("0.04"))
    with pytest.raises(BudgetExceeded):
        client.complete(req(), CTX)
    assert client.calls == 1


def test_exhausted_retries_reraise(build, req):
    client = build([FAIL(), FAIL(), FAIL()])
    with pytest.raises(ProviderError):
        client.complete(req(), CTX)
    assert client.calls == 3


def test_ledger_persists_across_sessions(build, req, tmp_path):
    p = tmp_path / "l.jsonl"
    build([OK("a", 1000, 100)], tracker_path=p).complete(req(), CTX)
    again = build([OK()], threshold=Decimal("0.03"), tracker_path=p)
    with pytest.raises(BudgetExceeded):
        again.complete(req(content="new"), CTX)
