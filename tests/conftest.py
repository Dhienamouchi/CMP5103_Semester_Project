import socket
from decimal import Decimal
from pathlib import Path

import pytest

from tot_game24.api.budget_guard import BudgetGuard
from tot_game24.api.cache import ResponseCache
from tot_game24.api.client import LLMClient
from tot_game24.api.cost_tracker import CostTracker
from tot_game24.api.schemas import CallContext, ChatMessage, LLMRequest, LLMResponse, ProviderError, Usage
from tot_game24.config import ApiConfig, Band, DatasetConfig, ModelPrice, PricingConfig

ROOT = Path(__file__).resolve().parents[1]

# A complete experimental context for tests that do not care about its values.
CTX = CallContext("e", "puzzle_0001", 0, "io", 1, "v1")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any attempt to open a socket fails the test: proves tests stay offline."""
    def blocked(*a, **k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def make_dataset_cfg(tmp_path, **kw) -> DatasetConfig:
    base = dict(version="t", seed=1, target=24, number_min=1, number_max=13, allow_repeats=True,
                num_puzzles=10, max_candidates=2000, difficulty_metric="distinct_solution_count",
                puzzles_path=tmp_path / "p.json", manifest_path=tmp_path / "m.json")
    cfg = {**base, **kw}
    # default: one band covering every solvable puzzle (no stratification)
    cfg.setdefault("bands", (Band("all", 1, None, cfg["num_puzzles"]),))
    return DatasetConfig(**cfg)


@pytest.fixture
def dataset_cfg(tmp_path):
    return make_dataset_cfg(tmp_path)


PRICE = ModelPrice("prov", "model-a", Decimal(10), Decimal(20), "2000-01-01", "test")


@pytest.fixture
def pricing():
    return PricingConfig(1, "USD", (PRICE, ModelPrice("prov", "model-b", Decimal(1), Decimal(1), "t", "t")))


@pytest.fixture
def api_cfg():
    return ApiConfig("prov", "http://x", "model-a", 0.0, 256, 2000, 2, 0.0, 1.0,
                     Decimal(10), Decimal(10))


def make_request(model="model-a", provider="prov", base_url="http://x", content="hi", **kw):
    base = dict(provider=provider, base_url=base_url, model=model,
                messages=(ChatMessage("user", content),), temperature=0.0, max_output_tokens=256)
    return LLMRequest(**{**base, **kw})


@pytest.fixture
def req():
    return make_request


class FakeClient(LLMClient):
    """Scripted provider: each item is a LLMResponse or an exception to raise."""
    def __init__(self, script, *a, **k):
        super().__init__(*a, **k)
        self.script, self.calls = list(script), 0

    def _send(self, request):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


OK = lambda text="x", i=100, o=50: LLMResponse(text, "stop", Usage(i, o))  # noqa: E731
FAIL = lambda: ProviderError("boom")  # noqa: E731


@pytest.fixture
def build(tmp_path, api_cfg, pricing):
    def _build(script, threshold=Decimal(10), cfg=None, tracker_path=None):
        tracker = CostTracker(tracker_path)
        guard = BudgetGuard(tracker, threshold)
        cache = ResponseCache(tmp_path / "cache")
        return FakeClient(script, cfg or api_cfg, pricing, cache, tracker, guard, sleep=lambda s: None)
    return _build
