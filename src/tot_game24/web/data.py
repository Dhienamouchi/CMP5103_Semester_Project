"""Read side of the dashboard. Evaluation is `summarize()`, run on a snapshot in a temporary
directory, so viewing never writes into outputs/ or results/."""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from tot_game24.api.cost_tracker import CostRecord
from tot_game24.config import load_dataset_config, load_experiment_config
from tot_game24.experiments.pilot import load_pilot
from tot_game24.game24.puzzles import load_puzzles
from tot_game24.game24.validator import validate_expression
from tot_game24.reporting.lenient import lenient
from tot_game24.reporting.summarize import SummaryError, summarize

ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
METHODS = ("io", "cot", "tot_bfs")  # cot_sc is a placeholder in the package


@dataclass(frozen=True)
class Paths:
    config_dir: Path
    out_dir: Path | None = None  # tests only; None = the paths of experiment.yaml

    @property
    def raw(self) -> Path:
        return self.out_dir or load_experiment_config(self.config_dir / "experiment.yaml").raw_dir

    @property
    def ledger(self) -> Path:
        if self.out_dir:
            return self.out_dir / "cost_log.jsonl"
        return load_experiment_config(self.config_dir / "experiment.yaml").cost_log_path

    @property
    def meta(self) -> Path:
        """Launch details and logs of dashboard runs (not part of the research outputs)."""
        return self.out_dir / "dashboard" if self.out_dir else self.raw.parent / "dashboard"


def pilot_selection(paths: Paths):
    dataset = load_dataset_config(paths.config_dir / "dataset.yaml")
    pilot = load_pilot(paths.config_dir / "pilot_io.yaml", dataset)
    return dataset, pilot


def _lines(path: Path, parse) -> list[tuple[str, object]]:
    """(line, parsed) pairs; a half-written line of a running experiment is skipped."""
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append((line, parse(line)))
            except (ValueError, TypeError, ArithmeticError):
                pass
    return out


def ledger_records(paths: Paths) -> list[tuple[str, CostRecord]]:
    return _lines(paths.ledger, CostRecord.from_json)


def costs(records: list[CostRecord]) -> dict:
    paid = [r for r in records if not r.cache_hit]
    known = [c for r in paid for c in [r.provider_cost_usd if r.provider_cost_usd is not None
                                       else r.estimated_cost_usd] if c is not None]
    tokens = lambda key: sum(getattr(r, key) or 0 for r in paid)
    return {"charged_usd": str(sum((r.charge for r in paid), Decimal(0))),
            "measured_usd": str(sum(known, Decimal(0))), "calls": len(paid),
            "input_tokens": tokens("input_tokens"), "output_tokens": tokens("output_tokens")}


def read_meta(paths: Paths, experiment_id: str) -> dict | None:
    try:
        return json.loads((paths.meta / f"{experiment_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def experiment_ids(paths: Paths, records) -> set[str]:
    ids = {r.experiment_id for _, r in records if r.experiment_id and r.method != "smoke"}
    if paths.raw.exists():
        ids |= {p.stem for p in paths.raw.glob("*.jsonl") if p != paths.ledger}
    if paths.meta.exists():
        ids |= {p.stem for p in paths.meta.glob("*.json")}
    return {i for i in ids if ID_RE.fullmatch(i)}


def load_experiment(paths: Paths, experiment_id: str, live: set[str], records=None) -> dict:
    records = ledger_records(paths) if records is None else records
    mine = [(line, r) for line, r in records if r.experiment_id == experiment_id]
    recs = [r for _, r in mine]
    meta = read_meta(paths, experiment_id)
    raw_path = paths.raw / f"{experiment_id}.jsonl"
    raw = _lines(raw_path, json.loads)
    dataset, pilot = pilot_selection(paths)

    summary, error = None, None
    if raw or meta:
        expected = meta["puzzle_ids"] if meta else pilot.puzzle_ids
        with tempfile.TemporaryDirectory() as tmp:
            snap, ledger = Path(tmp) / "raw.jsonl", Path(tmp) / "ledger.jsonl"
            snap.write_text("".join(l + "\n" for l, _ in raw), encoding="utf-8")
            ledger.write_text("".join(l + "\n" for l, _ in mine), encoding="utf-8")
            try:
                s = summarize(experiment_id, snap, ledger, load_puzzles(dataset.puzzles_path),
                              expected, Path(tmp) / "processed")
                summary = json.loads(json.dumps(s, default=str))
            except (SummaryError, KeyError) as e:
                error = str(e)

    # Kept apart from `summary`, so strict outcomes and the exported file stay as summarize() made them.
    relaxed = {}
    texts = {row["puzzle_id"]: row["trace"].get("response_text") for _, row in raw}
    if summary:
        by_id = {p.id: p for p in load_puzzles(dataset.puzzles_path)}
        for r in summary["results"]:
            text = texts.get(r["puzzle_id"])
            expr = lenient(text) if text and r["outcome"] == "incorrect" else ""
            if expr:
                p = by_id[r["puzzle_id"]]
                relaxed[p.id] = {"answer": expr,
                                 "correct": validate_expression(expr, p.numbers, p.target).valid}

    if experiment_id in live and meta and meta["status"] in ("queued", "running"):
        status = meta["status"]
    elif meta and meta["status"] in ("running", "queued"):
        status = "interrupted"
    elif meta and meta["status"] in ("failed", "interrupted"):
        status = meta["status"]
    elif summary:
        status = "partial" if summary["partial"] else "completed"
    else:
        status = "unreadable" if error else "ledger only"

    stamps = [r.timestamp for r in recs if r.timestamp]
    return {"id": experiment_id, "method": (meta or {}).get("method") or (recs[0].method if recs else
            raw[0][1].get("method") if raw else None),
            "model": (meta or {}).get("model") or (recs[0].model if recs else None),
            "dataset": dataset.version, "status": status, "date": min(stamps) if stamps else (meta or {}).get("created"),
            "cost": costs(recs), "summary": summary, "lenient": relaxed, "error": (meta or {}).get("error") or error,
            "params": (meta or {}).get("params"), "has_raw": bool(raw)}


def list_experiments(paths: Paths, live: set[str]) -> list[dict]:
    records = ledger_records(paths)
    rows = [load_experiment(paths, i, live, records) for i in experiment_ids(paths, records)]
    return sorted(rows, key=lambda r: r["date"] or "", reverse=True)


def overview(paths: Paths, live: set[str]) -> dict:
    rows = list_experiments(paths, live)
    by_method: dict[str, dict] = {}
    for r in rows:
        if r["summary"]:
            m = by_method.setdefault(f"{r['method'] or '?'} · {r['model'] or '?'}", {"correct": 0, "evaluated": 0})
            m["correct"] += r["summary"]["counts"]["correct"]
            m["evaluated"] += r["summary"]["evaluated"]
    return {"total": len(rows),
            "completed": sum(r["status"] == "completed" for r in rows),
            "partial": sum(r["status"] in ("partial", "interrupted", "failed") for r in rows),
            "other": sum(r["status"] in ("ledger only", "unreadable") for r in rows),
            "correct": sum(m["correct"] for m in by_method.values()),
            "evaluated": sum(m["evaluated"] for m in by_method.values()),
            "by_method": by_method,
            "cost": costs([r for _, r in ledger_records(paths)]),  # whole ledger, smoke test included
            "recent": [{k: v for k, v in r.items() if k != "summary"} for r in rows[:5]]}
