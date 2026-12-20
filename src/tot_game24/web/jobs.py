"""One background experiment at a time, run through `run_pilot` so that dataset verification,
the unused-ID check, budget guard, cache and retries are exactly those of the CLI."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from tot_game24.api.budget_guard import BudgetGuard
from tot_game24.api.cost_tracker import CostTracker, lookup_price, reservation_cost
from tot_game24.api.openai_adapter import key_var, load_api_key
from tot_game24.config import ConfigError, load_api_config, load_pricing_config
from tot_game24.experiments.pilot import check_new_experiment, run_pilot
from tot_game24.methods.base import Method
from tot_game24.methods.cot import CoTMethod
from tot_game24.methods.io import IOMethod
from tot_game24.methods.tot_bfs import ToTBFSMethod
from tot_game24.methods.tot_prompts import PROPOSE_PROMPT, VALUE_LAST_STEP_PROMPT, VALUE_PROMPT
from tot_game24.web.data import Paths, pilot_selection


class Busy(RuntimeError):
    pass


class Stopped(RuntimeError):
    """Stop button or server shutdown: no further request is sent."""


def model_files(config_dir: Path) -> dict[str, str]:
    """Selectable models: api.yaml (the default, first) and every api_*.yaml next to it."""
    names = ["api.yaml", *sorted(p.name for p in config_dir.glob("api_*.yaml"))]
    return {load_api_config(config_dir / n).model: n for n in names}


def make_method(name: str, breadth: int = 5, n_evaluate: int = 3) -> Method:
    return {"io": IOMethod, "cot": CoTMethod,
            "tot_bfs": lambda: ToTBFSMethod(breadth, n_evaluate)}[name]()


def describe(prompt: str) -> tuple[str, str]:
    """What a request asks, for the live view: (step, the part of the prompt that varies)."""
    lines = prompt.strip().split("\n")
    if prompt.startswith(VALUE_PROMPT.split("\n")[0]):
        return "scoring numbers", lines[-1]
    if prompt.startswith(VALUE_LAST_STEP_PROMPT.split("\n")[0]):
        return "checking an answer", lines[-2]
    asked = prompt.split("Input: ")[-1].split("\n")[0]
    if prompt.startswith(PROPOSE_PROMPT.split("\n")[0]):
        return "proposing next steps", asked
    return "answering", asked


class _Stoppable:
    """The client, refusing new requests once a stop is asked. The one in flight completes."""

    def __init__(self, client, job: "JobManager"):
        self.client, self.job, self.cfg = client, job, client.cfg

    def complete(self, request, ctx):
        if self.job.stop.is_set():
            raise Stopped("stopped before the next request")
        response = self.client.complete(request, ctx)
        step, asked = describe(request.messages[-1].content)
        self.job.activity.setdefault(ctx.puzzle_id, deque(maxlen=3)).appendleft(
            {"step": step, "input": asked, "reply": (response.text or "")[-600:]})
        return response


class _Tracked(Method):
    """Delegates to the real method and reports which puzzle is being solved."""

    def __init__(self, inner: Method, job: "JobManager"):
        self.inner, self.job = inner, job
        self.name, self.prompt_version, self.config = inner.name, inner.prompt_version, inner.config

    def solve(self, puzzle, client, ctx):
        if self.job.stop.is_set():
            raise Stopped("stopped before the next request")
        self.job.current = puzzle.id
        self.job.log(f"{ctx.experiment_id} {puzzle.id}: started {list(puzzle.numbers)}")
        try:
            result = self.inner.solve(puzzle, _Stoppable(client, self.job), ctx)
        except Exception as e:
            self.job.log(f"{ctx.experiment_id} {puzzle.id}: not evaluated: {type(e).__name__}: {e}")
            raise
        self.job.log(f"{ctx.experiment_id} {puzzle.id}: answer {result.answer!r}")
        return result


class JobManager:
    def __init__(self, paths: Paths, sdk_client: Any = None):
        self.paths, self.sdk_client = paths, sdk_client
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.thread: threading.Thread | None = None
        self.ids: list[str] = []
        self.active: str | None = None
        self.current: str | None = None
        self.lines: list[str] = []
        self.activity: dict[str, deque] = {}  # puzzle -> its latest model replies, newest first
        self.started = self.ended = 0.0

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def live_ids(self) -> set[str]:
        return set(self.ids) if self.running() else set()

    def elapsed(self) -> float:
        """Seconds since the launch (all repetitions); fixed once the run has ended."""
        return (time.monotonic() if self.running() else self.ended) - self.started

    def log(self, text: str) -> None:
        line = f"{datetime.now(timezone.utc):%H:%M:%S} {text}"
        self.lines.append(line)
        with (self.paths.meta / f"{self.active}.log").open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    def _save(self, meta: dict) -> None:
        path = self.paths.meta / f"{meta['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def api_file(self, model: str | None) -> str:
        files = model_files(self.paths.config_dir)
        if model is None:
            return "api.yaml"
        if model not in files:
            raise ConfigError(f"unknown model {model!r}; choose one of {list(files)}")
        return files[model]

    def estimate(self, method: str, puzzles: int, repetitions: int, breadth: int, n_evaluate: int,
                 model: str | None = None) -> dict:
        api = load_api_config(self.paths.config_dir / self.api_file(model))
        pricing = load_pricing_config(self.paths.config_dir / "pricing.yaml")
        cfg = make_method(method, breadth, n_evaluate).config(api)
        per_call = reservation_cost(lookup_price(pricing, cfg.provider, cfg.model), cfg.prompt_cache_ttl,
                                    cfg.max_input_tokens, cfg.max_output_tokens)
        tracker = CostTracker(self.paths.ledger)
        guard = BudgetGuard(tracker, api.safety_threshold_usd, api.max_budget_usd)
        # ToT's call count depends on how many lines the model proposes, so it has no sound bound.
        bound = None if method == "tot_bfs" else per_call * (cfg.max_retries + 1) * puzzles * repetitions
        return {"per_call_worst_usd": str(per_call),
                "upper_bound_usd": None if bound is None else str(bound),
                "spent_usd": str(guard.spent()), "threshold_usd": str(guard.threshold),
                "remaining_usd": str(guard.threshold - guard.spent())}

    def start(self, experiment_id: str, method: str, puzzle_ids: list[str], repetitions: int,
              breadth: int, n_evaluate: int, model: str | None = None) -> list[str]:
        with self.lock:
            if self.running():
                raise Busy("an experiment is already running")
            _, pilot = pilot_selection(self.paths)
            unknown = set(puzzle_ids) - set(pilot.puzzle_ids)
            if unknown or len(set(puzzle_ids)) != len(puzzle_ids):
                raise ConfigError("puzzle_ids must be distinct IDs from the frozen pilot selection")
            chosen = [p for p in pilot.puzzle_ids if p in puzzle_ids]  # pilot file order
            ids = [experiment_id] if repetitions == 1 else [f"{experiment_id}-r{i}" for i in range(repetitions)]
            tracker = CostTracker(self.paths.ledger)
            for i in ids:  # all IDs before anything starts
                check_new_experiment(i, self.paths.raw / f"{i}.jsonl", tracker)
                if (self.paths.meta / f"{i}.json").exists():
                    raise ConfigError(f"experiment ID {i!r} is already used; choose a new one")
            api_file = self.api_file(model)
            api = load_api_config(self.paths.config_dir / api_file)
            one = self.estimate(method, 1, 1, breadth, n_evaluate, model)
            if Decimal(one["per_call_worst_usd"]) > Decimal(one["remaining_usd"]):
                raise ConfigError("the remaining budget does not cover a single request")
            if self.sdk_client is None:
                load_api_key(var=key_var(api.base_url))  # fail now, not in the background; the value is discarded

            self.paths.meta.mkdir(parents=True, exist_ok=True)
            params = {"breadth": breadth, "n_evaluate": n_evaluate} if method == "tot_bfs" else {}
            metas = [{"id": i, "method": method, "puzzle_ids": chosen, "params": params, "model": api.model, "api_file": api_file,
                      "repetition": rep if repetitions > 1 else pilot.repetition, "status": "queued",
                      "error": None, "created": datetime.now(timezone.utc).isoformat()}
                     for rep, i in enumerate(ids)]
            for m in metas:
                self._save(m)
            self.ids, self.active, self.current, self.lines = ids, ids[0], None, []
            self.stop.clear()
            self.activity.clear()
            self.started = time.monotonic()
            # Not a daemon: killing a request in flight could leave a paid call out of the ledger.
            self.thread = threading.Thread(target=self._run, args=(metas, breadth, n_evaluate))
            self.thread.start()
            return ids

    def _run(self, metas: list[dict], breadth: int, n_evaluate: int) -> None:
        failure: tuple[str, str] | None = None
        for meta in metas:
            self.active, self.current = meta["id"], None
            self.activity.clear()  # repetitions share puzzle IDs
            if failure:
                meta["status"], meta["error"] = failure[0], "not started: " + failure[1]
                self._save(meta)
                continue
            meta["status"] = "running"
            self._save(meta)
            try:
                run_pilot(self.paths.config_dir, meta["id"],
                          method=_Tracked(make_method(meta["method"], breadth, n_evaluate), self),
                          puzzle_ids=tuple(meta["puzzle_ids"]), sdk_client=self.sdk_client,
                          out_dir=self.paths.out_dir, repetition=meta["repetition"], api_file=meta["api_file"])
                meta["status"] = "finished"  # completed or partial is decided from the results
            except Exception as e:  # budget, key, config, request size: stop and keep what exists
                failure = ("interrupted" if isinstance(e, Stopped) else "failed", f"{type(e).__name__}: {e}")
                meta["status"], meta["error"] = failure
                self.log(f"{meta['id']}: run stopped: {meta['error']}")
            self._save(meta)
        self.current, self.ended = None, time.monotonic()

    def request_stop(self) -> None:
        with self.lock:
            if not self.running():
                raise Busy("no experiment is running")
            if not self.stop.is_set():
                self.stop.set()
                self.log("stop requested")

    def shutdown(self) -> None:
        self.stop.set()
        if self.thread:
            self.thread.join()
