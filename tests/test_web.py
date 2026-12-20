"""Dashboard: fake SDK and temporary storage only."""
import json
import shutil
import socket
import threading

import pytest
from fastapi.testclient import TestClient

from conftest import ROOT
from test_pilot import PilotSDK, real_outputs
from tot_game24.config import ConfigError
from tot_game24.experiments.pilot import run_pilot
from tot_game24.web.app import create_app

IDS = ["puzzle_0012", "puzzle_0011", "puzzle_0015"]  # correct, truncated, incorrect
BODY = {"experiment_id": "ui-1", "method": "io", "puzzle_ids": IDS, "confirm": True}


CONNECT = socket.socket.connect  # saved before conftest blocks it


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Overrides conftest: asyncio on Windows needs a loopback socket pair; nothing else may connect."""
    def loopback_only(sock, address):
        assert address[0] in ("127.0.0.1", "::1"), "network access attempted in an offline test"
        return CONNECT(sock, address)
    monkeypatch.setattr(socket.socket, "connect", loopback_only)


@pytest.fixture(autouse=True)
def from_root(monkeypatch):
    monkeypatch.chdir(ROOT)
    before = real_outputs()
    yield
    assert real_outputs() == before


def client(out, sdk=None, config_dir="configs"):
    return TestClient(create_app(config_dir, out, sdk or PilotSDK()), base_url="http://127.0.0.1")


def wait(c):
    c.app.state.jobs.thread.join(timeout=30)
    assert not c.app.state.jobs.running()


def test_pages_options_and_no_secrets(tmp_path):
    c = client(tmp_path)
    assert "ToT Lab" in c.get("/").text and c.get("/app.js").status_code == 200
    assert c.get("/.env").status_code == 404 and c.get("/%2e%2e/%2e%2e/.env").status_code == 404
    o = c.get("/api/options").json()
    assert [m["name"] for m in o["methods"]] == ["io", "cot", "tot_bfs"] and len(o["puzzles"]) == 10
    assert {m["reasoning_effort"] for m in o["methods"]} == {"none"}
    assert c.get("/api/overview").json()["total"] == 0 and c.get("/api/job").json()["running"] is False


@pytest.mark.parametrize("change, code", [
    ({"method": "cot_sc"}, 422), ({"puzzle_ids": []}, 422), ({"puzzle_ids": ["puzzle_0007"]}, 400),
    ({"puzzle_ids": ["puzzle_0012"] * 2}, 400), ({"experiment_id": "../x"}, 422), ({"confirm": False}, 422),
    ({"repetitions": 6}, 422), ({"breadth": 0}, 422), ({"model": "other"}, 400),
])
def test_bad_configuration_sends_nothing(tmp_path, change, code):
    sdk = PilotSDK()
    r = client(tmp_path, sdk).post("/api/experiments", json={**BODY, **change})
    assert r.status_code == code and sdk.calls == 0 and not list(tmp_path.rglob("*.json*"))


def test_cross_site_and_foreign_host_are_refused(tmp_path):
    sdk = PilotSDK()
    c = client(tmp_path, sdk)
    assert c.post("/api/experiments", json=BODY, headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.post("/api/experiments", content=json.dumps(BODY),
                  headers={"Content-Type": "text/plain"}).status_code == 415
    assert c.get("/api/overview", headers={"Host": "evil.example"}).status_code == 400
    assert sdk.calls == 0


def test_run_results_export_and_duplicate_id(tmp_path):
    sdk = PilotSDK()
    c = client(tmp_path, sdk)
    assert c.post("/api/experiments", json=BODY).json() == {"ids": ["ui-1"]}
    wait(c)
    assert sdk.calls == 3
    e = c.get("/api/experiments/ui-1").json()
    assert e["status"] == "completed" and e["method"] == "io" and e["cost"]["calls"] == 3
    assert e["summary"]["counts"] == {"correct": 1, "incorrect": 1, "incomplete": 1, "not_evaluated": 0}
    assert e["cost"]["output_tokens"] == 150 and float(e["cost"]["charged_usd"]) > 0
    job = c.get("/api/job").json()
    assert job["running"] is False and len(job["attempted"]) == 3 and any("answer" in l for l in job["log"])
    assert set(job["activity"]) == set(IDS) and job["activity"]["puzzle_0012"][0]["step"] == "answering"
    assert job["elapsed_s"] >= 0 and c.get("/api/job").json()["elapsed_s"] == job["elapsed_s"]  # stops counting
    assert "started" in c.get("/api/experiments/ui-1/log").text
    assert c.get("/api/experiments/ui-1/export/raw").content == (tmp_path / "ui-1.jsonl").read_bytes()
    assert c.get("/api/experiments/ui-1/export/summary").json()["evaluated"] == 3
    over = c.get("/api/overview").json()
    assert (over["total"], over["completed"], over["correct"], over["evaluated"]) == (1, 1, 1, 3)
    assert c.post("/api/experiments", json=BODY).status_code == 400 and sdk.calls == 3
    assert c.get("/api/experiments/nope").status_code == 404
    assert not (tmp_path / "processed").exists()  # viewing writes nothing


def test_repetitions_are_recorded(tmp_path):
    c = client(tmp_path)
    r = c.post("/api/experiments", json={**BODY, "method": "cot", "repetitions": 2})
    assert r.json() == {"ids": ["ui-1-r0", "ui-1-r1"]}
    wait(c)
    for rep in (0, 1):
        rows = (tmp_path / f"ui-1-r{rep}.jsonl").read_text().splitlines()
        assert [json.loads(l)["repetition"] for l in rows] == [rep] * 3


def test_one_run_at_a_time_and_live_progress(tmp_path):
    entered, release = threading.Event(), threading.Event()
    sdk = PilotSDK()
    create = sdk.responses.create

    def slow(**kw):
        if sdk.calls == 1:
            entered.set()
            assert release.wait(30)
        return create(**kw)

    sdk.responses.create = slow
    c = client(tmp_path, sdk)
    assert c.post("/api/experiments", json=BODY).status_code == 202
    assert entered.wait(30)
    assert c.post("/api/experiments", json={**BODY, "experiment_id": "ui-2"}).status_code == 409
    j = c.get("/api/job").json()
    assert j["running"] and j["current"] == "puzzle_0012" and j["experiment"]["status"] == "running"
    assert j["experiment"]["summary"]["evaluated"] == 1  # pilot order: 0011 is done first

    # server shutdown: the puzzle in flight is kept, no further one is started
    c.app.state.jobs.stop.set()
    release.set()
    wait(c)
    e = c.get("/api/experiments/ui-1").json()
    assert e["status"] == "interrupted" and e["summary"]["evaluated"] == 2 and sdk.calls == 2


def test_stop_button_sends_no_further_request(tmp_path):
    entered, release = threading.Event(), threading.Event()
    sdk = PilotSDK()
    create = sdk.responses.create

    def slow(**kw):
        entered.set()
        assert release.wait(30)
        return create(**kw)

    sdk.responses.create = slow
    c = client(tmp_path, sdk)
    assert c.post("/api/job/stop", json={}).status_code == 409
    c.post("/api/experiments", json={**BODY, "method": "tot_bfs", "repetitions": 2})
    assert entered.wait(30)
    assert c.post("/api/job/stop", json={}).status_code == 202 and c.get("/api/job").json()["stopping"]
    release.set()
    wait(c)
    assert sdk.calls == 1  # ToT stops inside the puzzle; the second repetition never starts
    rows = {e["id"]: e for e in c.get("/api/experiments").json()}
    assert rows["ui-1-r0"]["status"] == rows["ui-1-r1"]["status"] == "interrupted"


def test_dead_process_shows_as_interrupted(tmp_path):
    c = client(tmp_path)
    c.post("/api/experiments", json=BODY)
    wait(c)
    path = tmp_path / "dashboard" / "ui-1.json"
    path.write_text(path.read_text().replace('"finished"', '"running"'))
    with (tmp_path / "ui-1.jsonl").open("a") as f:
        f.write('{"half-written')
    fresh = client(tmp_path)
    assert fresh.get("/api/experiments/ui-1").json()["status"] == "interrupted"
    assert fresh.get("/api/job").json()["running"] is False  # nothing restarts by itself


def test_provider_failure_gives_partial_run(tmp_path):
    c = client(tmp_path, PilotSDK(fail_from=2))
    c.post("/api/experiments", json=BODY)
    wait(c)
    e = c.get("/api/experiments/ui-1").json()
    assert e["status"] == "partial" and e["summary"]["counts"]["not_evaluated"] == 2
    assert float(e["cost"]["charged_usd"]) > float(e["cost"]["measured_usd"])


def test_budget_blocks_and_estimates(tmp_path):
    cfg = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", cfg)
    est = client(tmp_path / "a", config_dir=cfg).post(
        "/api/estimate", json={"method": "cot", "puzzle_ids": IDS}).json()
    assert float(est["per_call_worst_usd"]) == 0.001 and float(est["upper_bound_usd"]) == 0.027
    assert client(tmp_path / "a").post("/api/estimate", json={"method": "tot_bfs", "puzzle_ids": IDS}
                                       ).json()["upper_bound_usd"] is None
    api = cfg / "api.yaml"
    api.write_text(api.read_text().replace("safety_threshold_usd: 8.0", "safety_threshold_usd: 0.0000001"))
    sdk = PilotSDK()
    r = client(tmp_path / "b", sdk, cfg).post("/api/experiments", json=BODY)
    assert r.status_code == 400 and "budget" in r.json()["detail"] and sdk.calls == 0


def test_budget_hit_mid_run_stops_remaining_repetitions(tmp_path):
    cfg = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", cfg)
    api = cfg / "api.yaml"  # room for a few IO calls only
    api.write_text(api.read_text().replace("safety_threshold_usd: 8.0", "safety_threshold_usd: 0.00035"))
    sdk = PilotSDK()
    c = client(tmp_path / "out", sdk, cfg)
    assert c.post("/api/experiments", json={**BODY, "repetitions": 3}).status_code == 202
    wait(c)
    rows = {e["id"]: e for e in c.get("/api/experiments").json()}
    assert sdk.calls < 9 and rows["ui-1-r2"]["status"] == "failed"
    assert "BudgetExceeded" in rows["ui-1-r2"]["error"]


def test_existing_cli_results_load(tmp_path):
    run_pilot("configs", "old-1", sdk_client=PilotSDK(), out_dir=tmp_path)
    shutil.copy(ROOT / "results" / "data" / "cot-01.jsonl", tmp_path / "cot-01.jsonl")
    with (tmp_path / "cost_log.jsonl").open("a", encoding="utf-8") as f:
        f.write((ROOT / "results" / "data" / "cost_log.jsonl").read_text(encoding="utf-8"))
    c = client(tmp_path)
    rows = {e["id"]: e for e in c.get("/api/experiments").json()}
    assert rows["old-1"]["status"] == "completed" and rows["cot-01"]["status"] == "partial"
    assert rows["cot-01"]["summary"]["counts"] == json.loads(
        (ROOT / "results/summaries/cot-01/cot-01_summary.json").read_text())["counts"]
    assert rows["tot-probe-01"]["status"] == "ledger only" and "smoke-test" not in rows


def test_deepseek_model_runs_with_its_own_cost(tmp_path):
    from types import SimpleNamespace as NS
    from test_openai_adapter import resp

    def create(**kw):
        assert kw["model"] == "deepseek-v4-pro" and "prompt_cache_options" not in kw
        r = resp("Answer: 1", reasoning=0)
        r.usage.input_tokens_details = NS(cached_tokens=40)  # DeepSeek reports no cache writes
        return r

    c = client(tmp_path, NS(responses=NS(create=create)))
    assert c.get("/api/options").json()["models"] == ["gpt-6-luna", "deepseek-flash", "deepseek-v4-pro"]
    assert c.post("/api/experiments", json={**BODY, "model": "deepseek-v4-pro"}).status_code == 202
    wait(c)
    e = c.get("/api/experiments/ui-1").json()
    # 3 x (60 input at 1.32 + 40 cached at 0.044 + 50 output at 3.96) per million
    assert e["model"] == "deepseek-v4-pro" and float(e["cost"]["measured_usd"]) == pytest.approx(0.00083688)


def test_each_endpoint_gets_only_its_own_key(tmp_path, monkeypatch):
    from tot_game24.api.openai_adapter import MissingApiKey, key_var, load_api_key
    assert key_var("https://api.openai.com/v1") == "OPENAI_API_KEY"
    var = key_var("https://api.deepseek.com")
    monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-file\n", encoding="utf-8")
    with pytest.raises(MissingApiKey, match="DEEPSEEK_API_KEY"):
        load_api_key(env, var)


def test_lenient_reading_leaves_the_strict_score(tmp_path):
    from types import SimpleNamespace as NS
    from test_openai_adapter import resp

    reply = "**Answer:** (7 - 4 / 4) * 4 = 24\n\n\\[\n\\boxed{24}\n\\]"
    c = client(tmp_path, NS(responses=NS(create=lambda **kw: resp(reply, reasoning=0))))
    c.post("/api/experiments", json={**BODY, "puzzle_ids": ["puzzle_0012"]})
    wait(c)
    e = c.get("/api/experiments/ui-1").json()
    assert e["summary"]["counts"]["correct"] == 0 and e["summary"]["results"][0]["answer"] == "\\]"
    assert e["lenient"] == {"puzzle_0012": {"answer": "(7 - 4 / 4) * 4", "correct": True}}


def test_lenient_ignores_latex_inline_brackets():
    from tot_game24.reporting.lenient import lenient
    assert lenient(r"So: \(12 \times (4 / (11 - 9)) = 24\).") == "12 * (4 / (11 - 9))"


def test_tot_requests_are_labelled():
    from tot_game24.methods.tot_bfs import propose_prompt, value_prompt
    from tot_game24.web.jobs import describe

    assert describe(propose_prompt("4 5 6 10", "")) == ("proposing next steps", "4 5 6 10")
    assert describe(value_prompt("4 5 6 10", "10 - 4 = 6 (left: 5 6 6)\n")) == ("scoring numbers", "5 6 6")
    step, asked = describe(value_prompt("4 5 6 10", "Answer: (10 - 4) * (5 - 1) = 24\n"))
    assert step == "checking an answer" and asked.startswith("Answer: (10 - 4)")
    assert describe(propose_prompt("4 5 6 10", "6 * 4 = 24 (left: 24)\n"))[0] == "answering"


def test_fake_sdk_needs_its_own_directory():
    with pytest.raises(ConfigError):
        create_app(sdk_client=PilotSDK())
