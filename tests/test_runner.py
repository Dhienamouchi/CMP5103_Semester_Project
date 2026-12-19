import json
from decimal import Decimal

from tot_game24.api.schemas import CallContext
from tot_game24.experiments.runner import RunSpec, run
from tot_game24.game24.puzzles import Puzzle
from tot_game24.methods.base import Method, MethodResult


class Echo(Method):
    name = "io"

    def solve(self, puzzle, client, ctx):
        return MethodResult("answer", {"ctx": [ctx.experiment_id, ctx.puzzle_id, ctx.repetition]})


def test_runner_persists_raw_records(tmp_path, api_cfg):
    spec = RunSpec("e1", "io", ("puzzle_0002",), api_cfg, 1, 7, "v0")
    run(spec, Echo(), [Puzzle("puzzle_0001", (1, 2, 3, 4)), Puzzle("puzzle_0002", (4, 4, 4, 4))],
        None, tmp_path / "raw.jsonl")
    rec = json.loads((tmp_path / "raw.jsonl").read_text())
    assert rec["puzzle_id"] == "puzzle_0002" and rec["trace"]["ctx"] == ["e1", "puzzle_0002", 1]


def test_runner_propagates_context_to_every_api_call(build, api_cfg, req, tmp_path):
    from conftest import OK
    from tot_game24.methods.base import MethodResult

    class Calls(Method):
        name = "cot"

        def solve(self, puzzle, client, ctx):
            client.complete(req(content=puzzle.id), ctx)
            return MethodResult("a")

    client = build([OK(), OK(), OK(), OK()])
    puzzles = [Puzzle("puzzle_0001", (1, 2, 3, 4)), Puzzle("puzzle_0002", (4, 4, 4, 4))]
    raw = tmp_path / "r.jsonl"
    run(RunSpec("e1", "cot", ("puzzle_0001", "puzzle_0002"), api_cfg, 0, 11, "pv1"), Calls(), puzzles, client, raw)
    run(RunSpec("e1", "io", ("puzzle_0001",), api_cfg, 1, 22, "pv1"), Calls(), puzzles, client, raw)
    keys = [(r.method, r.seed, r.prompt_version, r.puzzle_id, r.repetition) for r in client.tracker.records]
    assert keys == [("cot", 11, "pv1", "puzzle_0001", 0), ("cot", 11, "pv1", "puzzle_0002", 0),
                    ("io", 22, "pv1", "puzzle_0001", 1)]
    assert all(r.request_id for r in client.tracker.records)
