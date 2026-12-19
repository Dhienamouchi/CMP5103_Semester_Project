"""The results script must rebuild from committed data and never replace it."""
import importlib.util
import shutil

import pytest

from conftest import ROOT

spec = importlib.util.spec_from_file_location("make_results", ROOT / "scripts" / "make_results.py")
make_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_results)


def test_fresh_clone_reproduces_the_committed_tables(tmp_path, monkeypatch):
    for d in ("configs", "data", "results", "docs"):
        shutil.copytree(ROOT / d, tmp_path / d)
    monkeypatch.chdir(tmp_path)  # no outputs/raw here, as in a fresh clone
    before = (tmp_path / "results" / "tables.md").read_text(encoding="utf-8")
    make_results.main()
    assert (tmp_path / "results" / "tables.md").read_text(encoding="utf-8") == before


def test_missing_data_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        make_results.main()
    assert list(tmp_path.iterdir()) == []


def test_live_runs_are_added_never_replaced(tmp_path):
    live, data = tmp_path / "live", tmp_path / "data"
    live.mkdir(), data.mkdir()
    (data / "cost_log.jsonl").write_text("a\nb\n")
    (data / "run.jsonl").write_text("1\n")
    (live / "cost_log.jsonl").write_text("c\n")  # a fresh ledger must not erase the committed one
    (live / "new.jsonl").write_text("2\n")
    make_results.add_live_runs(live, data)
    assert (data / "cost_log.jsonl").read_text() == "a\nb\nc\n" and (data / "new.jsonl").read_text() == "2\n"
    (live / "run.jsonl").write_text("other\n")
    (live / "cost_log.jsonl").write_text("d\n")
    with pytest.raises(SystemExit):
        make_results.add_live_runs(live, data)
    assert (data / "run.jsonl").read_text() == "1\n" and "d" not in (data / "cost_log.jsonl").read_text()
