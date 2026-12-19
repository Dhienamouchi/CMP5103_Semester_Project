import dataclasses
from decimal import Decimal

import pytest
import yaml
from conftest import ROOT

from tot_game24.config import (ConfigError, load_api_config, load_dataset_config,
                               load_experiment_config, load_pricing_config)

CFG = ROOT / "configs"


def rewrite(tmp_path, name, **changes):
    d = yaml.safe_load((CFG / name).read_text(encoding="utf-8"))
    for k, v in changes.items():
        d[k] = v
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d))
    return p


def test_committed_configs_load():
    assert load_dataset_config(CFG / "dataset.yaml").allow_repeats is True
    api = load_api_config(CFG / "api.yaml")
    api.require_model_selected()
    assert (api.provider, api.model, api.base_url) == ("openai", "gpt-6-luna", "https://api.openai.com/v1")
    assert api.reasoning_effort == "medium"
    assert (api.max_budget_usd, api.safety_threshold_usd) == (Decimal(10), Decimal(8))
    price = load_pricing_config(CFG / "pricing.yaml").lookup("openai", "gpt-6-luna")
    assert (price.input_usd_per_million_tokens, price.output_usd_per_million_tokens) == (
        Decimal("0.10"), Decimal("0.50"))
    assert load_experiment_config(CFG / "experiment.yaml").experiment_id is None


def test_unset_model_is_rejected_by_helper(tmp_path):
    p = rewrite(tmp_path, "api.yaml", model=None)
    with pytest.raises(ConfigError, match="model"):
        load_api_config(p).require_model_selected()
    with pytest.raises(ConfigError):
        load_api_config(rewrite(tmp_path, "api.yaml", reasoning_effort="  "))


def test_missing_field(tmp_path):
    p = tmp_path / "d.yaml"
    d = yaml.safe_load((CFG / "dataset.yaml").read_text())
    del d["allow_repeats"]
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError, match="allow_repeats"):
        load_dataset_config(p)


@pytest.mark.parametrize("name,loader,changes", [
    ("dataset.yaml", load_dataset_config, {"number_min": 20}),
    ("dataset.yaml", load_dataset_config, {"allow_repeats": "yes"}),
    ("dataset.yaml", load_dataset_config, {"max_candidates": 5}),
    ("api.yaml", load_api_config, {"budget": {"max_budget_usd": 50, "safety_threshold_usd": 5}}),
    ("api.yaml", load_api_config, {"budget": {"max_budget_usd": 10, "safety_threshold_usd": 11}}),
    ("api.yaml", load_api_config, {"max_retries": -1}),
    ("api.yaml", load_api_config, {"max_output_tokens": True}),
    ("pricing.yaml", load_pricing_config, {"currency": "EUR"}),
    ("pricing.yaml", load_pricing_config, {"models": [{"provider": "p", "model": "m"}]}),
    ("experiment.yaml", load_experiment_config, {"methods": ["bogus"]}),
])
def test_invalid_values(tmp_path, name, loader, changes):
    with pytest.raises(ConfigError):
        loader(rewrite(tmp_path, name, **changes))


def test_valid_pricing_entry(tmp_path):
    entry = {"provider": "p", "model": "m", "input_usd_per_million_tokens": 1,
             "output_usd_per_million_tokens": 2, "verified_on": "2000-01-01", "source_url": "u"}
    cfg = load_pricing_config(rewrite(tmp_path, "pricing.yaml", models=[entry]))
    assert cfg.lookup("p", "m").output_usd_per_million_tokens == Decimal(2)
    with pytest.raises(ConfigError, match="duplicate"):
        load_pricing_config(rewrite(tmp_path, "pricing.yaml", models=[entry, entry]))


def test_pilot_and_main_repetitions():
    c = load_experiment_config(CFG / "experiment.yaml")
    assert (c.pilot_repetitions, c.main_repetitions) == (1, 3)


def test_invalid_repetitions_and_bands(tmp_path):
    with pytest.raises(ConfigError):
        load_experiment_config(rewrite(tmp_path, "experiment.yaml", main={"repetitions": 0}))
    with pytest.raises(ConfigError, match="pilot"):
        load_experiment_config(rewrite(tmp_path, "experiment.yaml", pilot={}))
    good = [{"name": "a", "min_solutions": 1, "max_solutions": 4, "count": 50},
            {"name": "b", "min_solutions": 5, "max_solutions": None, "count": 50}]
    assert len(load_dataset_config(rewrite(tmp_path, "dataset.yaml", bands=good)).bands) == 2
    bad_sets = [
        [{**good[0], "count": 49}, good[1]],                                   # sum != num_puzzles
        [good[0], {**good[1], "min_solutions": 6}],                            # gap
        [good[0], {**good[1], "min_solutions": 4}],                            # overlap
        [{**good[0], "min_solutions": 2}, good[1]],                            # not from 1
        [good[0], {**good[1], "max_solutions": 9}],                            # not open-ended
        [],
    ]
    for bands in bad_sets:
        with pytest.raises(ConfigError):
            load_dataset_config(rewrite(tmp_path, "dataset.yaml", bands=bands))


def test_prompt_cache_ttl_and_cache_rates(tmp_path):
    api = load_api_config(CFG / "api.yaml")
    assert api.prompt_cache_ttl == "30m"
    p = load_pricing_config(CFG / "pricing.yaml").lookup("openai", "gpt-6-luna")
    assert (p.cached_input_usd_per_million_tokens, p.cache_write_30min_usd_per_million_tokens,
            p.cache_write_12h_usd_per_million_tokens) == (Decimal("0.01"), Decimal("0.125"), Decimal("0.25"))
    assert load_api_config(rewrite(tmp_path, "api.yaml", prompt_cache_ttl=None)).prompt_cache_ttl is None
    with pytest.raises(ConfigError, match="12-hour"):
        load_api_config(rewrite(tmp_path, "api.yaml", prompt_cache_ttl="12h"))
    with pytest.raises(ConfigError):
        load_api_config(rewrite(tmp_path, "api.yaml", prompt_cache_ttl="1h"))
    bad = {"provider": "p", "model": "m", "input_usd_per_million_tokens": 1, "output_usd_per_million_tokens": 2,
           "verified_on": "t", "source_url": "u", "cached_input_usd_per_million_tokens": -1}
    with pytest.raises(ConfigError):
        load_pricing_config(rewrite(tmp_path, "pricing.yaml", models=[bad]))
