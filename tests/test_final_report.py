"""The final report's figures, verdict analysis and tables must match what the scripts generate."""
import importlib.util
import json

from conftest import ROOT

from tot_game24.api.cache import cache_key
from tot_game24.api.client import request_from_config
from tot_game24.api.schemas import CallContext, ChatMessage
from tot_game24.config import load_api_config
from tot_game24.methods.cot import reasoning_free_config
from tot_game24.methods.tot_bfs import propose_prompt, value_of, value_prompt


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replies():
    return json.loads((ROOT / "results/data/tot-probe-replies.json").read_text(encoding="utf-8"))


def test_probe_replies_match_successful_ledger_entries_and_their_prompts():
    ledger = [json.loads(line) for line in (ROOT / "results/data/cost_log.jsonl").read_text().splitlines()]
    ok = {r["request_id"]: r for r in ledger if r["status"] == "success" and r["experiment_id"].startswith("tot")}
    assert {r["request_id"] for r in replies()} == set(ok) and len(replies()) == len(ok) == 8
    cfg = reasoning_free_config(load_api_config(ROOT / "configs/api.yaml"))
    for r in replies():
        row = ok[r["request_id"]]
        prompt = (propose_prompt("4 4 4 7", "") if r["kind"] == "propose"
                  else value_prompt("4 4 4 7", r["state"] + "\n"))
        ctx = CallContext(**{k: row[k] for k in ("experiment_id", "method", "puzzle_id", "repetition",
                                                  "seed", "prompt_version")})
        request = request_from_config(cfg, (ChatMessage("user", prompt),), sample_index=r["sample_index"])
        assert cache_key(request, ctx) == r["request_id"]


def test_verdict_analysis_matches_the_search_and_the_committed_file():
    mod = script("analyze_verdicts")
    values = [r for r in replies() if r["kind"] == "value"]
    for state in {r["state"] for r in values}:
        texts = [r["text"] for r in values if r["state"] == state]
        assert mod.score(texts, mod.exact) == value_of(state + "\n", texts)  # same as tot_bfs.py
    assert sum(mod.exact(r["text"]) is not None for r in values) == 1
    assert sum(mod.tolerant(r["text"]) is not None for r in values) == 5
    assert mod.build(replies()) == (ROOT / "results/verdict_parsing.md").read_text(encoding="utf-8")


def test_lenient_extraction_takes_the_last_expression_and_never_solves():
    lenient = script("make_results").lenient
    assert lenient("**(7 − 4) × (4 + 4) = 24**") == "(7 - 4) * (4 + 4)"
    assert lenient("4 + 4 + 4 + 7 is wrong, try 7 * 4 - 4 * 1") == "7 * 4 - 4 * 1"
    assert lenient("no solution") == ""


def test_figures_are_regenerated_exactly(tmp_path, monkeypatch):
    mod = script("make_figures")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    mod.main()
    names = sorted(p.name for p in tmp_path.glob("*.svg"))
    assert names == sorted(p.name for p in (ROOT / "docs/figures").glob("*.svg")) and len(names) == 3
    for name in names:
        assert (tmp_path / name).read_bytes() == (ROOT / "docs/figures" / name).read_bytes()


def test_markdown_converter_covers_what_the_report_uses():
    to_html = script("make_pdf").to_html
    html = to_html("# T\n\n| a |\n|---|\n| `x*y` **b** |\n\n1. one\n   more\n\n![cap](f.svg)\n\n<!-- hidden -->")
    assert "<h1>T</h1>" in html and "<td><code>x*y</code> <b>b</b></td>" in html
    assert "<li>one more</li>" in html and '<img src="f.svg"' in html and "hidden" not in html
    report = to_html((ROOT / "docs/REPORT_FINAL.md").read_text(encoding="utf-8"))
    assert "**" not in report.split("<pre>")[0] and report.count("<img ") == 3
