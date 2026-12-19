import json
import re
from collections import Counter

import pytest
from conftest import ROOT, make_dataset_cfg

from tot_game24.config import load_dataset_config
from tot_game24.game24.puzzles import (DatasetError, Puzzle, canonical, checksum, generate_dataset,
                                       load_puzzles, validate_puzzle, verify_dataset, write_dataset)
from tot_game24.game24.solver import is_solvable


def test_fixed_seed_reproducible(dataset_cfg):
    a = generate_dataset(dataset_cfg)
    b = generate_dataset(dataset_cfg)
    assert a == b


def test_different_seed_differs(tmp_path):
    a, _ = generate_dataset(make_dataset_cfg(tmp_path, seed=1))
    b, _ = generate_dataset(make_dataset_cfg(tmp_path, seed=2))
    assert a != b


def test_schema_and_ids(dataset_cfg):
    puzzles, m = generate_dataset(dataset_cfg)
    assert [p.id for p in puzzles] == [f"puzzle_{i:04d}" for i in range(1, 11)]
    assert m["puzzle_ids"] == [p.id for p in puzzles]
    for p in puzzles:
        validate_puzzle(p, dataset_cfg)
        assert set(p.to_dict()) == {"id", "numbers", "target"}  # no ground truth leaks


def test_unique_and_solvable(dataset_cfg):
    puzzles, _ = generate_dataset(dataset_cfg)
    assert len({p.numbers for p in puzzles}) == len(puzzles)
    assert all(is_solvable(p.numbers) for p in puzzles)


def test_duplicate_detection_and_exclusion_records(tmp_path):
    cfg = make_dataset_cfg(tmp_path, number_max=4, num_puzzles=12, max_candidates=2000)
    puzzles, m = generate_dataset(cfg)
    assert m["duplicate_candidates"] > 0 and len(m["excluded_duplicates"]) == m["duplicate_candidates"]
    assert m["candidates_drawn"] == m["duplicate_candidates"] + m["unique_candidates"]
    assert m["unique_candidates"] == m["unsolvable_unique_candidates"] + m["solvable_unique_candidates"]
    assert all(not is_solvable(c) for c in m["excluded_unsolvable"])
    assert canonical([3, 1, 2, 2]) == canonical([2, 2, 1, 3])


def test_number_domain(tmp_path):
    cfg = make_dataset_cfg(tmp_path, number_min=3, number_max=9)
    puzzles, _ = generate_dataset(cfg)
    assert all(3 <= n <= 9 for p in puzzles for n in p.numbers)
    with pytest.raises(DatasetError):
        validate_puzzle(Puzzle("puzzle_0001", (1, 2, 3, 4), 24), cfg)
    with pytest.raises(DatasetError):
        validate_puzzle(Puzzle("puzzle_0001", (3, 4, 5, 14), 24), make_dataset_cfg(tmp_path))


def test_repeat_policy(tmp_path):
    strict = make_dataset_cfg(tmp_path, allow_repeats=False, num_puzzles=30)
    puzzles, _ = generate_dataset(strict)
    assert all(len(set(p.numbers)) == 4 for p in puzzles)
    with pytest.raises(DatasetError):
        validate_puzzle(Puzzle("puzzle_0001", (3, 3, 8, 8), 24), strict)
    validate_puzzle(Puzzle("puzzle_0001", (3, 3, 8, 8), 24), make_dataset_cfg(tmp_path))  # allowed


def test_infeasible_raises(tmp_path):
    with pytest.raises(DatasetError):
        generate_dataset(make_dataset_cfg(tmp_path, number_max=2, num_puzzles=5, max_candidates=50))


# --- committed dataset ---------------------------------------------------------------------

@pytest.fixture
def committed():
    cfg = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    return cfg.__class__(**{**cfg.__dict__, "puzzles_path": ROOT / cfg.puzzles_path,
                            "manifest_path": ROOT / cfg.manifest_path})


def test_committed_dataset_matches_regeneration(committed):
    assert verify_dataset(committed) == []


def test_manifest_consistency(committed):
    m = json.loads(committed.manifest_path.read_text(encoding="utf-8"))
    puzzles = load_puzzles(committed.puzzles_path)
    assert m["puzzle_ids"] == [p.id for p in puzzles]
    assert len(puzzles) == committed.num_puzzles
    assert m["puzzles_sha256"] == checksum(puzzles) and re.fullmatch(r"[0-9a-f]{64}", m["puzzles_sha256"])
    assert (m["seed"], m["allow_repeats"], m["number_range"]) == (
        committed.seed, committed.allow_repeats, [committed.number_min, committed.number_max])
    assert set(m["difficulty"]["per_puzzle"]) == set(m["puzzle_ids"])
    for p in puzzles:
        validate_puzzle(p, committed)


def test_verify_detects_tampering(tmp_path, dataset_cfg):
    write_dataset(dataset_cfg)
    assert verify_dataset(dataset_cfg) == []
    data = json.loads(dataset_cfg.puzzles_path.read_text())
    data[0]["numbers"] = [13, 13, 13, 13]
    dataset_cfg.puzzles_path.write_text(json.dumps(data))
    assert verify_dataset(dataset_cfg)


# --- stratified selection --------------------------------------------------------------------

def test_stratified_bands_respected(tmp_path):
    from collections import Counter
    from tot_game24.config import Band
    from tot_game24.game24.solver import solution_count
    bands = (Band("hard", 1, 4, 4), Band("medium", 5, 12, 3), Band("easy", 13, None, 3))
    cfg = make_dataset_cfg(tmp_path, bands=bands)
    puzzles, m = generate_dataset(cfg)
    assert m["band_counts"] == {"hard": 4, "medium": 3, "easy": 3}
    assert [b["quota"] for b in m["bands"]] == [4, 3, 3]
    assert (m["bands"][0]["min_solutions"], m["bands"][0]["max_solutions"]) == (1, 4)
    got = Counter()
    for p in puzzles:
        n = solution_count(p.numbers)
        assert m["difficulty"]["per_puzzle"][p.id] == n
        name = m["difficulty"]["band_of_puzzle"][p.id]
        b = next(b for b in bands if b.name == name)
        assert n >= b.min_solutions and (b.max_solutions is None or n <= b.max_solutions)
        got[name] += 1
    assert got == {"hard": 4, "medium": 3, "easy": 3}
    assert m["seed"] == cfg.seed and m["puzzle_ids"] == [p.id for p in puzzles]
    assert m["unique_candidates"] == (m["unsolvable_unique_candidates"] + m["solvable_unique_candidates"])
    assert m["solvable_unique_candidates"] == m["selected_puzzles"] + m["excluded_band_full_candidates"]
    assert generate_dataset(cfg) == (puzzles, m)   # deterministic


def test_unfillable_quota_raises(tmp_path):
    from tot_game24.config import Band
    # domain 1..3 has only 15 multisets, so a quota of 50 can never be met
    cfg = make_dataset_cfg(tmp_path, number_max=3, num_puzzles=50, max_candidates=400,
                           bands=(Band("all", 1, None, 50),))
    with pytest.raises(DatasetError, match="quota"):
        generate_dataset(cfg)


def test_committed_dataset_is_stratified(committed):
    m = json.loads(committed.manifest_path.read_text(encoding="utf-8"))
    assert m["band_counts"] == {b.name: b.count for b in committed.bands}
    assert m["dataset_version"] == committed.version
