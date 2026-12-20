"""The 10-puzzle IO pilot. Reads difficulty labels from the manifest, never from the solver."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tot_game24.api.budget_guard import BudgetGuard
from tot_game24.api.cache import ResponseCache
from tot_game24.api.cost_tracker import CostTracker
from tot_game24.api.openai_adapter import OpenAIClient
from tot_game24.config import (ConfigError, DatasetConfig, load_api_config, load_dataset_config,
                               load_experiment_config, load_pricing_config)
from tot_game24.experiments.runner import RunSpec, run
from tot_game24.game24.puzzles import load_puzzles, verify_dataset
from tot_game24.methods.base import Method
from tot_game24.methods.io import IOMethod

PILOT_BAND_COUNTS = {"hard": 4, "medium": 3, "easy": 3}


@dataclass(frozen=True)
class Pilot:
    repetition: int
    seed: int
    puzzle_ids: tuple[str, ...]  # in file order: the order they run in


def check_new_experiment(experiment_id: str, raw_path: Path, tracker: CostTracker) -> None:
    """Refuse an experiment ID that has been used, so no puzzle gets a second attempt."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id):
        raise ConfigError(f"experiment ID may only use letters, digits, '-' and '_': {experiment_id!r}")
    if raw_path.exists():
        raise ConfigError(f"{raw_path} already exists; choose a new experiment ID")
    if any(r.experiment_id == experiment_id for r in tracker.records):
        raise ConfigError(f"the cost ledger already has calls for {experiment_id!r}; choose a new experiment ID")


def load_pilot(pilot_path: str | Path, dataset_cfg: DatasetConfig) -> Pilot:
    d = yaml.safe_load(Path(pilot_path).read_text(encoding="utf-8"))
    if not isinstance(d, dict) or d.get("method") != "io":
        raise ConfigError(f"{pilot_path}: method must be 'io'")
    groups = d.get("puzzles")
    if not isinstance(groups, dict) or not all(isinstance(v, list) for v in groups.values()):
        raise ConfigError("puzzles must map each band to a list of IDs")
    counts = {band: len(ids) for band, ids in groups.items()}
    if counts != PILOT_BAND_COUNTS:
        raise ConfigError(f"pilot needs {PILOT_BAND_COUNTS} puzzles per band, got {counts}")
    for key in ("repetition", "seed"):
        if type(d.get(key)) is not int or d[key] < 0:
            raise ConfigError(f"{key} must be a non-negative integer")

    known = {p.id for p in load_puzzles(dataset_cfg.puzzles_path)}
    manifest = json.loads(dataset_cfg.manifest_path.read_text(encoding="utf-8"))
    labels = manifest["difficulty"]["band_of_puzzle"]
    ids: list[str] = []
    for band, group in groups.items():
        for pid in group:
            if pid in ids:
                raise ConfigError(f"duplicate puzzle ID {pid}")
            if pid not in known:
                raise ConfigError(f"unknown puzzle ID {pid}")
            if labels.get(pid) != band:
                raise ConfigError(f"{pid} is listed as {band} but the manifest says {labels.get(pid)}")
            ids.append(pid)
    return Pilot(d["repetition"], d["seed"], tuple(ids))


def run_pilot(config_dir: str | Path, experiment_id: str, *, method: Method | None = None,
              puzzle_ids: tuple[str, ...] | None = None, sdk_client: Any = None,
              out_dir: str | Path | None = None, repetition: int | None = None,
              api_file: str = "api.yaml") -> Path:
    """Run the IO pilot and return the raw results file. Paid unless `sdk_client` is a fake."""
    if sdk_client is not None and out_dir is None:
        raise ConfigError("a fake SDK needs its own out_dir, so it cannot touch the real outputs")
    cfg_dir = Path(config_dir)
    api = load_api_config(cfg_dir / api_file)
    pricing = load_pricing_config(cfg_dir / "pricing.yaml")
    exp = load_experiment_config(cfg_dir / "experiment.yaml")
    dataset = load_dataset_config(cfg_dir / "dataset.yaml")
    problems = verify_dataset(dataset)
    if problems:
        raise ConfigError("dataset verification failed: " + "; ".join(problems))
    pilot = load_pilot(cfg_dir / "pilot_io.yaml", dataset)

    method = method or IOMethod()
    ids = pilot.puzzle_ids if puzzle_ids is None else tuple(puzzle_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(pilot.puzzle_ids):
        raise ConfigError("puzzle_ids must be distinct IDs from the frozen pilot selection")
    method_cfg = method.config(api)

    out = None if out_dir is None else Path(out_dir)
    raw_path = (out or exp.raw_dir) / f"{experiment_id}.jsonl"
    tracker = CostTracker(out / "cost_log.jsonl" if out else exp.cost_log_path)
    check_new_experiment(experiment_id, raw_path, tracker)
    guard = BudgetGuard(tracker, api.safety_threshold_usd, api.max_budget_usd)
    client = OpenAIClient(method_cfg, pricing, ResponseCache(out / "cache" if out else exp.cache_dir),
                          tracker, guard, sdk_client=sdk_client)
    spec = RunSpec(experiment_id, method.name, ids, method_cfg,
                   pilot.repetition if repetition is None else repetition, pilot.seed, method.prompt_version)
    run(spec, method, load_puzzles(dataset.puzzles_path), client, raw_path)
    return raw_path
