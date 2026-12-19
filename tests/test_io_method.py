"""IOMethod through the real OpenAI adapter, with the SDK faked (no network)."""
import json

import openai
import pytest

from test_openai_adapter import REQ, FakeSDK, resp
from tot_game24.api.budget_guard import BudgetExceeded, BudgetGuard
from tot_game24.api.cache import ResponseCache
from tot_game24.api.cost_tracker import CostTracker
from tot_game24.api.openai_adapter import OpenAIClient
from tot_game24.api.schemas import CallContext, ProviderError
from tot_game24.config import load_api_config, load_pricing_config
from tot_game24.game24.puzzles import Puzzle
from tot_game24.methods.io import IOMethod
from tot_game24.methods.io_prompt import PROMPT_VERSION, build_io_prompt
from conftest import ROOT

PUZZLE = Puzzle("puzzle_0001", (1, 2, 3, 4))
CTX = CallContext("e1", PUZZLE.id, 0, "io", 7, PROMPT_VERSION)


@pytest.fixture
def make(tmp_path):
    def _make(*script):
        cfg = load_api_config(ROOT / "configs" / "api.yaml")
        sdk, tracker = FakeSDK(script), CostTracker(tmp_path / "ledger.jsonl")
        client = OpenAIClient(cfg, load_pricing_config(ROOT / "configs" / "pricing.yaml"),
                              ResponseCache(tmp_path / "cache"), tracker,
                              BudgetGuard(tracker, cfg.safety_threshold_usd), sdk_client=sdk,
                              sleep=lambda s: None)
        return client, sdk
    return _make


def test_request_sent_and_shared_config_unchanged(make):
    client, sdk = make(resp("Answer: (1 + 2 + 3) * 4 = 24"))
    before = client.cfg
    IOMethod().solve(PUZZLE, client, CTX)
    sent = sdk.calls[0]
    assert sent["input"] == [{"role": "user", "content": build_io_prompt(PUZZLE.numbers)}]
    assert sent["model"] == "gpt-6-luna"
    assert sent["reasoning"] == {"effort": "none"}
    assert sent["max_output_tokens"] == 128
    assert "temperature" not in sent
    assert client.cfg is before
    assert (client.cfg.reasoning_effort, client.cfg.max_output_tokens) == ("medium", 2048)


def test_complete_response_is_extracted_and_traced(make):
    client, _ = make(resp("Answer: (1 + 2 + 3) * 4 = 24"))
    result = IOMethod().solve(PUZZLE, client, CTX)
    assert result.answer == "(1 + 2 + 3) * 4 "
    trace = json.loads(json.dumps(result.trace))
    assert trace["complete"] is True and trace["finish_reason"] == "stop"
    assert trace["response_text"] == "Answer: (1 + 2 + 3) * 4 = 24"
    assert trace["temperature"] is None and trace["reasoning_effort"] == "none"
    assert trace["max_output_tokens"] == 128 and trace["prompt_version"] == PROMPT_VERSION


@pytest.mark.parametrize("response, finish_reason", [
    (resp("Answer: 1 +", status="incomplete", reason="max_output_tokens"), "length"),
    (resp(""), "empty"),
])
def test_incomplete_or_empty_gives_no_answer(make, response, finish_reason):
    client, sdk = make(response)
    result = IOMethod().solve(PUZZLE, client, CTX)
    assert result.answer is None and len(sdk.calls) == 1
    assert result.trace["complete"] is False and result.trace["finish_reason"] == finish_reason
    json.dumps(result.trace)


def test_invalid_answer_is_not_retried(make):
    client, sdk = make(resp("Answer: 1 + 1 = 24"))
    assert IOMethod().solve(PUZZLE, client, CTX).answer == "1 + 1 "
    assert len(sdk.calls) == 1


@pytest.mark.parametrize("version", ["other-v1", None])
def test_wrong_prompt_version_rejected_before_call(make, version):
    client, sdk = make()
    ctx = CallContext("e1", PUZZLE.id, 0, "io", 7, version)
    with pytest.raises(ValueError, match="prompt_version"):
        IOMethod().solve(PUZZLE, client, ctx)
    assert sdk.calls == [] and client.tracker.records == []


def test_provider_error_propagates_after_transport_retries(make):
    client, sdk = make(*[openai.APIConnectionError(request=REQ) for _ in range(3)])
    with pytest.raises(ProviderError):
        IOMethod().solve(PUZZLE, client, CTX)
    assert len(sdk.calls) == 3  # first attempt + max_retries


def test_budget_exceeded_propagates(make):
    client, sdk = make()
    client.guard.threshold = 0
    with pytest.raises(BudgetExceeded):
        IOMethod().solve(PUZZLE, client, CTX)
    assert sdk.calls == []


def test_ledger_records_context(make):
    client, _ = make(resp("Answer: 24"))
    IOMethod().solve(PUZZLE, client, CTX)
    (r,) = client.tracker.records
    assert (r.experiment_id, r.puzzle_id, r.repetition, r.method, r.seed, r.prompt_version) == (
        "e1", PUZZLE.id, 0, "io", 7, PROMPT_VERSION)
    assert r.status == "success" and r.model == "gpt-6-luna"


def test_puzzles_differ_only_in_their_input(make):
    """The requests of io-pilot-01's puzzle_0011 (answered) and puzzle_0015 (HTTP 400)."""
    client, sdk = make(resp("Answer: 24"), resp("Answer: 24"))
    for numbers in ((6, 7, 7, 10), (2, 6, 7, 10)):
        IOMethod().solve(Puzzle(PUZZLE.id, numbers), client, CTX)
    first, second = sdk.calls
    assert [k for k in first if first[k] != second[k]] == ["input"]
