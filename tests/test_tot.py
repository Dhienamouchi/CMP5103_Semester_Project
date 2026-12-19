"""CoT and ToT ports, offline. Prompt checksums pin the authors' text."""
import hashlib

import pytest

from conftest import ROOT
from test_openai_adapter import resp
from tot_game24.experiments.pilot import run_pilot
from tot_game24.config import ConfigError
from tot_game24.methods import tot_prompts
from tot_game24.methods.cot import CoTMethod
from tot_game24.methods.tot_bfs import ToTBFSMethod, current_numbers, propose_prompt, value_of, value_prompt
from tot_game24.reporting.summarize import summarize
from tot_game24.game24.puzzles import load_puzzles
from types import SimpleNamespace as NS
import json

HASHES = {"COT_PROMPT": "4bb41de6017be3519c5ecc004034dca98ffdb9f820a9d88f746f97611d7d54d6", "PROPOSE_PROMPT": "2d5e71e7adb9524f5317d973ddfc0200cd238834df9fbfad8c380c431d7def99", "VALUE_PROMPT": "1ae3a66b5087d8fdaad696a003468e6d294ee8fd2ed68b4894c8cfb7e6cd3b86", "VALUE_LAST_STEP_PROMPT": "29a1469475c7dcd3f4ab18394a316b135d24c51e9ca5763f35b4d06667c8e7cb"}


def test_prompts_are_unchanged():
    for name, digest in HASHES.items():
        assert hashlib.sha256(getattr(tot_prompts, name).encode()).hexdigest() == digest, name


def test_original_helpers():
    y = "4 + 8 = 12 (left: 6 6 12)\n"
    assert current_numbers(y) == "6 6 12" and "6 6 12" in propose_prompt("4 4 6 8", y)
    assert value_prompt("x", y).endswith("6 6 12\n")
    assert value_of(y, ["..\nsure", "..\nlikely", "impossible"]) == 21.001
    assert value_of("a\nb\nc\nd\n", ["sure"]) == 0  # fourth line must be an "Answer"


class SDK:
    """Proposes the four lines of (6 - 4 / 4) ... for 4 4 4 7 and values every state "sure"."""
    lines = ["4 / 4 = 1 (left: 1 4 7)", "7 - 1 = 6 (left: 4 6)", "6 * 4 = 24 (left: 24)",
             "Answer: (7 - 4 / 4) * 4 = 24"]

    def __init__(self):
        self.sent = []
        self.responses = NS(create=self.create)

    def create(self, **kw):
        self.sent.append(kw)
        prompt = kw["input"][0]["content"]
        if "Evaluate if" in prompt or prompt.endswith("Judge:"):
            return resp("sure", reasoning=0)
        step = 3 if "Steps:" in prompt else {"4 4 4 7": 0, "1 4 7": 1, "4 6": 2}[
            prompt.strip().split("\n")[-2 if prompt.strip().endswith(":") else -1].removeprefix("Input: ")]
        return resp(self.lines[step], reasoning=0)


@pytest.mark.parametrize("method, calls_at_least", [(CoTMethod(), 1), (ToTBFSMethod(1, 3), 13)])
def test_method_end_to_end(tmp_path, monkeypatch, method, calls_at_least):
    monkeypatch.chdir(ROOT)
    sdk = SDK() if method.name == "tot_bfs" else NS(responses=NS(
        create=lambda **kw: resp("Steps:\n...\nAnswer: (7 - 4 / 4) * 4 = 24", reasoning=0)))
    raw = run_pilot("configs", "t", method=method, puzzle_ids=("puzzle_0012",), sdk_client=sdk,
                    out_dir=tmp_path)
    row = json.loads(raw.read_text())
    assert row["answer"] == "(7 - 4 / 4) * 4 " and row["method"] == method.name
    s = summarize("t", raw, tmp_path / "cost_log.jsonl", load_puzzles("data/puzzles.json"),
                  ("puzzle_0012",), tmp_path / "p")
    assert s["counts"]["correct"] == 1 and s["any_candidate_correct"] == 1
    assert s["results"][0]["attempts"] >= calls_at_least
    assert s["results"][0]["input_tokens"] == 100 * s["results"][0]["attempts"]  # summed over calls


def test_puzzle_ids_must_come_from_the_frozen_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ConfigError, match="frozen"):
        run_pilot("configs", "t", puzzle_ids=("puzzle_0099",), sdk_client=NS(), out_dir=tmp_path)
