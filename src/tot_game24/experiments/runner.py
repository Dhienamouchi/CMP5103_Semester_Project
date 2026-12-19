"""Offline plumbing for future experiments: run specification and raw-output storage."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from tot_game24.api.client import LLMClient
from tot_game24.api.schemas import CallContext, ProviderError
from tot_game24.config import ApiConfig
from tot_game24.game24.puzzles import Puzzle
from tot_game24.methods.base import Method


@dataclass(frozen=True)
class RunSpec:
    experiment_id: str
    method: str                  # one of config.KNOWN_METHODS
    puzzle_ids: tuple[str, ...]
    model: ApiConfig
    repetition: int
    seed: int
    prompt_version: str


@dataclass
class RawRecord:
    experiment_id: str
    method: str
    puzzle_id: str
    repetition: int
    seed: int
    prompt_version: str
    provider: str | None
    model: str | None
    answer: str | None
    trace: dict[str, Any]


def append_raw(path: Path, rec: RawRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(asdict(rec), sort_keys=True) + "\n")


def run(spec: RunSpec, method: Method, puzzles: Sequence[Puzzle], client: LLMClient,
        raw_path: Path) -> None:
    """Call `method` for each selected puzzle and persist raw outputs.
    The cost ledger is written by the client. Contains no reasoning logic."""
    by_id = {p.id: p for p in puzzles}
    for pid in spec.puzzle_ids:
        ctx = CallContext(spec.experiment_id, pid, spec.repetition, spec.method, spec.seed,
                          spec.prompt_version)
        try:
            res = method.solve(by_id[pid], client, ctx)
        except ProviderError as err:  # infrastructure failure: no raw line, so "not_evaluated"
            print(f"{pid}: not evaluated ({err})", file=sys.stderr)
            continue
        append_raw(raw_path, RawRecord(spec.experiment_id, spec.method, pid, spec.repetition,
                                       spec.seed, spec.prompt_version, spec.model.provider,
                                       spec.model.model, res.answer, res.trace))
