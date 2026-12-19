"""Puzzle representation, reproducible dataset generation, manifest and verification.

Puzzles carry only (id, numbers, target). Solutions and difficulty are ground
truth and live only in the manifest as counts; no expression is ever stored here.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tot_game24.config import DatasetConfig
from tot_game24.game24.solver import solution_count

NUMBERS_PER_PUZZLE = 4
GENERATOR_NAME = "stratified_first_fit_v2"


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Puzzle:
    id: str
    numbers: tuple[int, ...]  # canonical: sorted ascending
    target: int = 24

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "numbers": list(self.numbers), "target": self.target}


def canonical(numbers) -> tuple[int, ...]:
    """Order-independent representation used for duplicate detection."""
    return tuple(sorted(int(n) for n in numbers))


def validate_puzzle(p: Puzzle, cfg: DatasetConfig) -> None:
    """Raise DatasetError if the puzzle breaks the configured domain rules."""
    if not (isinstance(p.id, str) and p.id.startswith("puzzle_")):
        raise DatasetError(f"bad id {p.id!r}")
    if len(p.numbers) != NUMBERS_PER_PUZZLE:
        raise DatasetError(f"{p.id}: need {NUMBERS_PER_PUZZLE} numbers")
    if any(type(n) is not int or not cfg.number_min <= n <= cfg.number_max for n in p.numbers):
        raise DatasetError(f"{p.id}: numbers outside [{cfg.number_min}, {cfg.number_max}]")
    if not cfg.allow_repeats and len(set(p.numbers)) != len(p.numbers):
        raise DatasetError(f"{p.id}: repeated values not allowed by config")
    if p.target != cfg.target:
        raise DatasetError(f"{p.id}: target {p.target} != {cfg.target}")


def dumps(obj: Any) -> str:
    """Canonical JSON text (sorted keys, LF) so files and checksums are byte-stable."""
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def checksum(puzzles: list[Puzzle]) -> str:
    return hashlib.sha256(dumps([p.to_dict() for p in puzzles]).encode("utf-8")).hexdigest()


def _band_index(cfg: DatasetConfig, n_solutions: int) -> int:
    for i, b in enumerate(cfg.bands):
        if n_solutions >= b.min_solutions and (b.max_solutions is None or n_solutions <= b.max_solutions):
            return i
    raise DatasetError(f"no band for solution count {n_solutions}")  # unreachable if bands validated


def generate_dataset(cfg: DatasetConfig) -> tuple[list[Puzzle], dict[str, Any]]:
    """Deterministic for a fixed cfg. Candidates are drawn uniformly (ordered draws, then
    sorted) from the configured domain; each unique solvable candidate is binned by exact
    solution count, and kept if its band's quota is not yet full (first-fit in draw order)."""
    rng = random.Random(cfg.seed)
    quota = [b.count for b in cfg.bands]
    filled = [0] * len(cfg.bands)
    seen: set[tuple[int, ...]] = set()
    selected: list[tuple[int, ...]] = []
    counts: dict[str, int] = {}
    band_of: dict[str, str] = {}
    duplicates: list[list[int]] = []
    unsolvable: list[list[int]] = []
    band_full: list[list[int]] = []
    solvable_unique = 0
    drawn = 0
    while filled != quota and drawn < cfg.max_candidates:
        drawn += 1
        if cfg.allow_repeats:
            raw = [rng.randint(cfg.number_min, cfg.number_max) for _ in range(NUMBERS_PER_PUZZLE)]
        else:
            raw = rng.sample(range(cfg.number_min, cfg.number_max + 1), NUMBERS_PER_PUZZLE)
        key = canonical(raw)
        if key in seen:
            duplicates.append(list(key))
            continue
        seen.add(key)
        n_sol = solution_count(key, cfg.target)
        if n_sol == 0:
            unsolvable.append(list(key))
            continue
        solvable_unique += 1
        i = _band_index(cfg, n_sol)
        if filled[i] >= quota[i]:
            band_full.append(list(key))
            continue
        filled[i] += 1
        selected.append(key)
        pid = f"puzzle_{len(selected):04d}"
        counts[pid] = n_sol
        band_of[pid] = cfg.bands[i].name
    if filled != quota:
        short = {b.name: f"{f}/{q}" for b, f, q in zip(cfg.bands, filled, quota) if f < q}
        raise DatasetError(f"quota not met in {cfg.max_candidates} candidates: {short}; "
                           "raise max_candidates or adjust bands")

    puzzles = [Puzzle(f"puzzle_{i:04d}", nums, cfg.target) for i, nums in enumerate(selected, 1)]
    for p in puzzles:
        validate_puzzle(p, cfg)
    vals = list(counts.values())
    manifest = {
        "dataset_version": cfg.version,
        "generator": GENERATOR_NAME,
        "seed": cfg.seed,
        "target": cfg.target,
        "number_range": [cfg.number_min, cfg.number_max],
        "allow_repeats": cfg.allow_repeats,
        "candidates_drawn": drawn,
        "duplicate_candidates": len(duplicates),
        "unique_candidates": len(seen),
        "unsolvable_unique_candidates": len(unsolvable),
        "solvable_unique_candidates": solvable_unique,
        "excluded_band_full_candidates": len(band_full),
        "selected_puzzles": len(puzzles),
        "selection_procedure": "Stratified by difficulty band. Candidates are drawn uniformly over "
                               "ordered 4-tuples from the number range (then sorted), deduplicated, "
                               "and solved exactly. A unique solvable candidate is selected if its "
                               "band quota is not yet full (first-fit in draw order); otherwise it "
                               "is excluded. Ids follow selection order.",
        "excluded_duplicates": duplicates,
        "excluded_unsolvable": unsolvable,
        "excluded_band_full": band_full,
        "bands": [{"name": b.name, "min_solutions": b.min_solutions, "max_solutions": b.max_solutions,
                   "quota": b.count, "selected": f} for b, f in zip(cfg.bands, filled)],
        "band_counts": {b.name: f for b, f in zip(cfg.bands, filled)},
        "difficulty": {
            "metric": cfg.difficulty_metric,
            "definition": "Number of distinct expression strings using each input exactly once with "
                          "+ - * / that evaluate exactly (Fraction) to the target. Operands of + and * "
                          "are sorted at every node, so commutative variants count once; "
                          "associativity and algebraic identities are NOT collapsed. Division by "
                          "zero branches are discarded.",
            "min": min(vals), "median": statistics.median(vals), "max": max(vals),
            "per_puzzle": counts,
            "band_of_puzzle": band_of,
        },
        "puzzle_ids": [p.id for p in puzzles],
        "puzzles_sha256": checksum(puzzles),
        "note": "Independently generated; NOT the original paper's 4nums.com test set.",
    }
    return puzzles, manifest


def write_dataset(cfg: DatasetConfig) -> tuple[list[Puzzle], dict[str, Any]]:
    puzzles, manifest = generate_dataset(cfg)
    for path, obj in ((cfg.puzzles_path, [p.to_dict() for p in puzzles]), (cfg.manifest_path, manifest)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(dumps(obj).encode("utf-8"))  # bytes: keep LF on Windows
    return puzzles, manifest


def load_puzzles(path: str | Path) -> list[Puzzle]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return [Puzzle(d["id"], tuple(d["numbers"]), d["target"]) for d in raw]
    except (KeyError, TypeError) as e:
        raise DatasetError(f"malformed puzzle file {path}: {e!r}") from e


def verify_dataset(cfg: DatasetConfig) -> list[str]:
    """Return a list of problems (empty = committed files match a fresh regeneration)."""
    problems: list[str] = []
    try:
        committed = load_puzzles(cfg.puzzles_path)
        manifest = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, DatasetError) as e:
        return [f"cannot read committed dataset: {e}"]
    fresh, fresh_manifest = generate_dataset(cfg)
    if committed != fresh:
        problems.append("puzzles.json differs from regenerated puzzles")
    if manifest != fresh_manifest:
        problems.append("dataset_manifest.json differs from regenerated manifest")
    if manifest.get("puzzles_sha256") != checksum(committed):
        problems.append("manifest checksum does not match committed puzzles.json")
    return problems
