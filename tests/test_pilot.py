"""Pilot selection, duplicate protection, driver and summarizer. Fake SDK, temporary storage only."""
import json
import shutil
from decimal import Decimal
from types import SimpleNamespace as NS

import openai
import pytest

from conftest import ROOT
from test_openai_adapter import REQ, resp, usage_obj
from tot_game24.api.budget_guard import BudgetExceeded
from tot_game24.cli import main
from tot_game24.config import ConfigError, load_dataset_config
from tot_game24.experiments.pilot import load_pilot, run_pilot
from tot_game24.game24.puzzles import load_puzzles
from tot_game24.reporting.summarize import SummaryError, format_report, summarize

CORRECT = {"4 4 4 7": "(7 - 4 / 4) * 4"}  # puzzle_0012
TRUNCATED = "6 7 7 10"                     # puzzle_0011


@pytest.fixture(autouse=True)
def from_root(monkeypatch):
    monkeypatch.chdir(ROOT)  # dataset.yaml holds paths relative to the project root


class PilotSDK:
    """Answers by puzzle; `fail_from` makes every call from that number on a network error."""
    def __init__(self, fail_from=None):
        self.calls, self.fail_from = 0, fail_from
        self.responses = NS(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        if self.fail_from and self.calls >= self.fail_from:
            raise openai.APIConnectionError(request=REQ)
        numbers = kw["input"][0]["content"].strip().split("\n")[-1].removeprefix("Input: ")
        if numbers == TRUNCATED:
            return resp("Answer: (", status="incomplete", reason="max_output_tokens", reasoning=0)
        return resp(f"Answer: {CORRECT.get(numbers, '1 + 1')} = 24", reasoning=0)


def pilot_cfg():
    ds = load_dataset_config("configs/dataset.yaml")
    return ds, load_pilot("configs/pilot_io.yaml", ds)


def report(out, experiment_id="t1", ledger=None):
    ds, pilot = pilot_cfg()
    return summarize(experiment_id, out / f"{experiment_id}.jsonl", ledger or out / "cost_log.jsonl",
                     load_puzzles(ds.puzzles_path), pilot.puzzle_ids, out / "processed")


def real_outputs():
    return {p: p.stat().st_mtime_ns for p in (ROOT / "outputs").rglob("*") if p.is_file()}


# --- selection ---------------------------------------------------------------------------------

def test_selection_and_distribution():
    ds, pilot = pilot_cfg()
    labels = json.loads(ds.manifest_path.read_text())["difficulty"]["band_of_puzzle"]
    bands = [labels[i] for i in pilot.puzzle_ids]
    assert len(set(pilot.puzzle_ids)) == 10
    assert [bands.count(b) for b in ("hard", "medium", "easy")] == [4, 3, 3]


@pytest.mark.parametrize("old, new, message", [
    ("puzzle_0011", "puzzle_9999", "unknown puzzle ID"),
    ("puzzle_0011", "puzzle_0012", "duplicate puzzle ID"),
    ("puzzle_0011", "puzzle_0003", "manifest says easy"),
    ("puzzle_0011, ", "", "per band"),
    ("method: io", "method: cot", "method must be"),
])
def test_bad_selection_is_refused(tmp_path, old, new, message):
    text = (ROOT / "configs" / "pilot_io.yaml").read_text()
    bad = tmp_path / "pilot.yaml"
    bad.write_text(text.replace(old, new, 1))
    with pytest.raises(ConfigError, match=message):
        load_pilot(bad, load_dataset_config("configs/dataset.yaml"))


# --- driver and summary --------------------------------------------------------------------------

def test_full_run_outcomes_costs_and_isolation(tmp_path):
    before, sdk = real_outputs(), PilotSDK()
    raw = run_pilot("configs", "t1", sdk_client=sdk, out_dir=tmp_path)
    s = report(tmp_path)
    assert sdk.calls == 10 and len(raw.read_text().splitlines()) == 10  # invalid answers not retried
    assert s["counts"] == {"correct": 1, "incorrect": 8, "incomplete": 1, "not_evaluated": 0}
    assert s["success_rate_percent"] == 10 and s["partial"] is False  # incomplete stays in the total
    by_id = {r["puzzle_id"]: r for r in s["results"]}
    assert by_id["puzzle_0012"]["outcome"] == "correct"
    assert by_id["puzzle_0011"]["outcome"] == "incomplete" and by_id["puzzle_0011"]["answer"] is None
    assert by_id["puzzle_0015"]["error"] == "wrong_numbers"
    assert s["cost_usd"] == {"total": Decimal("0.00035"), "puzzles": 10}  # 10 x (100 in, 50 out)
    assert s["input_tokens"] == {"mean": 100, "puzzles": 10} and s["output_tokens"]["mean"] == 50
    assert s["latency_s"]["puzzles"] == 10
    saved = json.loads((tmp_path / "processed" / "t1_summary.json").read_text())
    assert saved["counts"] == s["counts"] and len(saved["results"]) == 10
    assert all(pid in format_report(s) for pid in by_id)
    assert real_outputs() == before


def test_missing_usage_is_unknown_not_zero(tmp_path):
    sdk = NS(responses=NS(create=lambda **kw: resp("Answer: 1", usage=False)))
    run_pilot("configs", "t1", sdk_client=sdk, out_dir=tmp_path)
    s = report(tmp_path)
    assert s["cost_usd"] == {"total": None, "puzzles": 0} and s["input_tokens"]["mean"] is None
    assert s["reserved_for_failed_or_unknown_usd"] > 0


def test_missing_ledger_entries_are_flagged(tmp_path):
    run_pilot("configs", "t1", sdk_client=PilotSDK(), out_dir=tmp_path)
    s = report(tmp_path, ledger=tmp_path / "empty.jsonl")
    assert all(r["ledger_missing"] and r["cost_usd"] is None for r in s["results"])
    assert s["cost_usd"]["total"] is None


def test_provider_failure_skips_puzzle_and_blocks_rerun(tmp_path):
    run_pilot("configs", "t1", sdk_client=PilotSDK(fail_from=3), out_dir=tmp_path)
    s = report(tmp_path)
    assert s["partial"] and s["evaluated"] == 2 and s["counts"]["not_evaluated"] == 8
    failed = s["results"][2]
    assert failed["outcome"] == "not_evaluated" and failed["attempts"] == 3
    assert failed["cost_usd"] is None and failed["reserved_usd"] > 0
    sdk = PilotSDK()
    with pytest.raises(ConfigError, match="new experiment ID"):
        run_pilot("configs", "t1", sdk_client=sdk, out_dir=tmp_path)
    assert sdk.calls == 0


def test_failure_before_first_result_still_blocks_rerun(tmp_path):
    run_pilot("configs", "t1", sdk_client=PilotSDK(fail_from=1), out_dir=tmp_path)
    assert not (tmp_path / "t1.jsonl").exists()
    with pytest.raises(ConfigError, match="cost ledger"):
        run_pilot("configs", "t1", sdk_client=PilotSDK(), out_dir=tmp_path)
    run_pilot("configs", "t2", sdk_client=PilotSDK(), out_dir=tmp_path)  # a new ID runs


def test_budget_exception_sends_nothing(tmp_path):
    cfg = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", cfg)
    api = cfg / "api.yaml"
    api.write_text(api.read_text().replace("safety_threshold_usd: 8.0", "safety_threshold_usd: 0.0000001"))
    sdk = PilotSDK()
    with pytest.raises(BudgetExceeded):
        run_pilot(cfg, "t1", sdk_client=sdk, out_dir=tmp_path / "out")
    assert sdk.calls == 0


def test_fake_sdk_requires_its_own_directory():
    with pytest.raises(ConfigError, match="out_dir"):
        run_pilot("configs", "t1", sdk_client=PilotSDK())


@pytest.mark.parametrize("change, message", [
    (lambda lines: lines + lines[:1], "duplicate result"),
    (lambda lines: [lines[0].replace('"t1"', '"other"', 1)] + lines[1:], "experiment"),
    (lambda lines: [lines[0].replace('"seed": 0', '"seed": 9')] + lines[1:], "context does not match"),
])
def test_bad_raw_results_are_rejected(tmp_path, change, message):
    raw = run_pilot("configs", "t1", sdk_client=PilotSDK(), out_dir=tmp_path)
    raw.write_text("\n".join(change(raw.read_text().splitlines())) + "\n")
    with pytest.raises(SummaryError, match=message):
        report(tmp_path)


def test_cli_without_confirm_sends_nothing(capsys):
    before = real_outputs()
    assert main(["pilot-io", "--experiment-id", "preview"]) == 2
    assert "Nothing was sent" in capsys.readouterr().err and real_outputs() == before


@pytest.mark.parametrize("experiment_id", ["", "../x", "a b"])
def test_unsafe_experiment_id_is_refused(tmp_path, experiment_id):
    sdk = PilotSDK()
    with pytest.raises(ConfigError, match="experiment ID"):
        run_pilot("configs", experiment_id, sdk_client=sdk, out_dir=tmp_path)
    assert sdk.calls == 0 and not [p for p in tmp_path.rglob("*") if p.is_file()]
