import dataclasses

from tot_game24.api.cache import ResponseCache, cache_key
from tot_game24.api.schemas import LLMResponse, ProviderError

from conftest import CTX, FAIL, OK


def test_key_stable_and_sensitive(req):
    base = req()
    assert cache_key(base, CTX) == cache_key(req(), CTX)
    variants = [req(provider="other"), req(base_url="http://y"), req(model="model-b"),
                req(content="hello"), req(temperature=0.7), req(max_output_tokens=10),
                req(params={"top_p": 0.5}), req(sample_index=1)]
    keys = {cache_key(v, CTX) for v in variants} | {cache_key(base, CTX)}
    assert len(keys) == len(variants) + 1


def test_providers_and_models_do_not_share_entries(tmp_path, req):
    c = ResponseCache(tmp_path)
    c.put(req(), OK("A"), CTX)
    assert c.get(req(provider="other"), CTX) is None
    assert c.get(req(model="model-b"), CTX) is None
    assert c.get(req(), CTX).text == "A"


def test_hit_and_miss_through_client(build, req):
    client = build([OK("A")])
    assert client.complete(req(), CTX).text == "A"
    assert client.complete(req(), CTX).text == "A"       # served from cache
    assert client.calls == 1
    assert [r.cache_hit for r in client.tracker.records] == [False, True]


def test_failed_requests_not_cached(build, req):
    client = build([FAIL(), FAIL(), FAIL()])
    try:
        client.complete(req(), CTX)
    except ProviderError:
        pass
    assert client.cache.get(req(), CTX) is None


def test_incomplete_response_not_cached(build, req):
    client = build([LLMResponse("partial", "length", None), OK("full")])
    assert client.complete(req(), CTX).text == "partial"
    assert client.cache.get(req(), CTX) is None
    assert client.complete(req(), CTX).text == "full"     # re-sent, not served stale
    assert client.calls == 2


def test_corrupt_entry_is_a_miss(tmp_path, req):
    c = ResponseCache(tmp_path)
    c.put(req(), OK(), CTX)
    for f in tmp_path.glob("*.json"):
        f.write_text("{not json")
    assert c.get(req(), CTX) is None


# --- context-aware identity ----------------------------------------------------------------

from tot_game24.api.schemas import CallContext  # noqa: E402


def ctx(**kw):
    base = dict(experiment_id="e", puzzle_id="puzzle_0001", repetition=0, method="cot",
                seed=100, prompt_version="v1")
    return CallContext(**{**base, **kw})


def test_same_run_hits_cache_and_persists_across_clients(build, req, tmp_path):
    first = build([OK("A")])
    assert first.complete(req(), ctx()).text == "A"
    again = build([])                      # fresh client, same cache dir, nothing scripted
    assert again.complete(req(), ctx()).text == "A"
    assert again.calls == 0 and again.tracker.records[0].cache_hit


import pytest  # noqa: E402


@pytest.mark.parametrize("other", [ctx(seed=101), ctx(repetition=1), ctx(method="io"),
                                   ctx(experiment_id="e2"), ctx(prompt_version="v2"),
                                   ctx(puzzle_id="puzzle_0002")])
def test_different_context_is_a_miss(build, req, other):
    client = build([OK("A"), OK("B")])
    assert client.complete(req(), ctx()).text == "A"
    assert client.complete(req(), other).text == "B"      # provider called again
    assert client.calls == 2


def test_repetition_and_seed_reproduction_scenario(build, req):
    """The audited bug: rep 0/seed 100 then rep 1/seed 101 must both reach the provider."""
    client = build([OK("A"), OK("B")])
    client.complete(req(), ctx(repetition=0, seed=100))
    client.complete(req(), ctx(repetition=1, seed=101))
    assert client.calls == 2 and not any(r.cache_hit for r in client.tracker.records)


def test_sample_indices_independent_within_a_run(build, req):
    client = build([OK("A"), OK("B")])
    assert client.complete(req(sample_index=0), ctx()).text == "A"
    assert client.complete(req(sample_index=1), ctx()).text == "B"
    assert client.complete(req(sample_index=0), ctx()).text == "A"   # still cached
    assert client.calls == 2


def test_ledger_request_id_is_context_aware(build, req):
    client = build([OK(), OK()])
    client.complete(req(), ctx(seed=1)); client.complete(req(), ctx(seed=2))
    ids = [r.request_id for r in client.tracker.records]
    assert ids[0] != ids[1] and ids == [cache_key(req(), ctx(seed=1)), cache_key(req(), ctx(seed=2))]


def test_incomplete_never_cached_under_context(build, req):
    client = build([LLMResponse("part", "length", None), OK("full")])
    client.complete(req(), ctx())
    assert client.cache.get(req(), ctx()) is None
    assert client.complete(req(), ctx()).text == "full" and client.calls == 2
    assert client.cache.get(req(), ctx()).text == "full"


# --- mandatory context ----------------------------------------------------------------------

from tot_game24.api.schemas import ContextError  # noqa: E402

FIELDS = ("experiment_id", "method", "puzzle_id", "repetition", "seed", "prompt_version")


BAD = [(f, None) for f in FIELDS] + [(f, v) for f in FIELDS if f not in ("repetition", "seed")
                                      for v in ("", "  ")]


@pytest.mark.parametrize("field,bad", BAD)
def test_incomplete_context_rejected_before_provider(build, req, field, bad):
    client = build([OK()])
    with pytest.raises(ContextError, match=field):
        client.complete(req(), ctx(**{field: bad}))
    assert client.calls == 0 and client.tracker.records == []
    with pytest.raises(ContextError):
        cache_key(req(), ctx(**{field: bad}))
    with pytest.raises(ContextError):
        client.cache.get(req(), ctx(**{field: bad}))
    with pytest.raises(ContextError):
        client.cache.put(req(), OK(), ctx(**{field: bad}))


def test_zero_repetition_and_seed_are_valid(build, req):
    client = build([OK("A")])
    assert client.complete(req(), ctx(repetition=0, seed=0)).text == "A"


def test_empty_context_rejected_everywhere(build, req):
    client = build([OK()])
    with pytest.raises(ContextError):
        client.complete(req(), CallContext())
    assert client.calls == 0


def test_context_argument_is_required(build, req):
    client = build([OK()])
    for call in (lambda: client.complete(req()), lambda: cache_key(req()),
                 lambda: client.cache.get(req()), lambda: client.cache.put(req(), OK())):
        with pytest.raises(TypeError):
            call()
