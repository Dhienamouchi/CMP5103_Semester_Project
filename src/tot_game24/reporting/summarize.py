"""Evaluate one experiment's raw results with the exact validator and join them to the cost ledger.
Missing usage or cost stays None; it is never counted as zero."""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from tot_game24.api.cost_tracker import CostRecord, CostTracker
from tot_game24.game24.puzzles import Puzzle
from tot_game24.game24.validator import validate_expression

_CONTEXT = ("experiment_id", "method", "puzzle_id", "repetition", "seed", "prompt_version")


class SummaryError(ValueError):
    pass


def _read_raw(raw_path: Path, experiment_id: str, expected_ids: Sequence[str]) -> dict[str, dict]:
    if not raw_path.exists():
        raise SummaryError(f"no raw results at {raw_path}")
    rows: dict[str, dict] = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row["puzzle_id"]
        if row["experiment_id"] != experiment_id:
            raise SummaryError(f"{raw_path} holds a record of experiment {row['experiment_id']!r}")
        if pid not in expected_ids:
            raise SummaryError(f"unexpected puzzle {pid} in {raw_path}")
        if pid in rows:
            raise SummaryError(f"duplicate result for {pid} in {raw_path}")
        rows[pid] = row
    return rows


def _cost(r: CostRecord) -> Decimal | None:
    return r.provider_cost_usd if r.provider_cost_usd is not None else r.estimated_cost_usd


def _usage(records: list[CostRecord]) -> dict:
    """Usage of one puzzle. Failed attempts have no measured cost, only a reserved maximum."""
    paid = [r for r in records if not r.cache_hit]
    replies = [r for r in paid if r.status != "error"]
    def total(key):  # over every reply: a ToT puzzle makes many calls
        values = [getattr(r, key) for r in replies]
        return sum(values) if values and None not in values else None

    costs = [_cost(r) for r in replies]
    return {
        "attempts": len(paid),
        "ledger_missing": not records,
        "input_tokens": total("input_tokens"),
        "cached_tokens": total("cached_tokens"),
        "output_tokens": total("output_tokens"),
        "reasoning_tokens": total("reasoning_tokens"),
        "latency_s": total("latency_s"),  # summed API time, without waits between retries
        "cost_usd": sum(costs, Decimal(0)) if costs and None not in costs else None,
        "reserved_usd": sum((r.charge for r in paid if _cost(r) is None), Decimal(0)),
    }


def _mean(rows: list[dict], key: str) -> dict:
    values = [r[key] for r in rows if r[key] is not None]
    return {"mean": sum(values) / len(values) if values else None, "puzzles": len(values)}


def summarize(experiment_id: str, raw_path: str | Path, ledger_path: str | Path,
              puzzles: Sequence[Puzzle], expected_ids: Sequence[str], processed_dir: str | Path) -> dict:
    raw = _read_raw(Path(raw_path), experiment_id, expected_ids)
    by_id = {p.id: p for p in puzzles}
    ledger = [r for r in CostTracker(ledger_path).records if r.experiment_id == experiment_id]
    stray = sorted({r.puzzle_id for r in ledger} - set(expected_ids))
    if stray:
        raise SummaryError(f"ledger has calls for unexpected puzzles: {stray}")

    results = []
    for pid in expected_ids:
        row = raw.get(pid)
        records = [r for r in ledger if r.puzzle_id == pid]
        entry = {"puzzle_id": pid, "numbers": list(by_id[pid].numbers), "answer": None,
                 "outcome": "not_evaluated", "error": None, "finish_reason": None,
                 "any_candidate_correct": None}
        if row is not None:
            if any(getattr(r, k) != row[k] for r in records for k in _CONTEXT):
                raise SummaryError(f"{pid}: ledger context does not match the raw result")
            entry["answer"] = row["answer"]
            entry["finish_reason"] = row["trace"].get("finish_reason")
            if row["answer"] is None:  # before the validator, which would only call it "empty"
                entry["outcome"] = "incomplete"
            else:
                check = validate_expression(row["answer"], by_id[pid].numbers, by_id[pid].target)
                entry["outcome"] = "correct" if check.valid else "incorrect"
                entry["error"] = None if check.valid else check.error.value
                entry["any_candidate_correct"] = any(
                    validate_expression(c, by_id[pid].numbers, by_id[pid].target).valid
                    for c in row["trace"].get("candidates", [row["answer"]]))
        results.append({**entry, **_usage(records)})

    counts = {k: sum(r["outcome"] == k for r in results)
              for k in ("correct", "incorrect", "incomplete", "not_evaluated")}
    evaluated = len(results) - counts["not_evaluated"]
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    summary = {
        "experiment_id": experiment_id,
        "partial": counts["not_evaluated"] > 0,
        "expected": len(results),
        "evaluated": evaluated,
        "counts": counts,
        "any_candidate_correct": sum(bool(r["any_candidate_correct"]) for r in results),
        "success_rate_percent": 100 * counts["correct"] / evaluated if evaluated else None,
        "input_tokens": _mean(results, "input_tokens"),
        "output_tokens": _mean(results, "output_tokens"),
        "latency_s": _mean(results, "latency_s"),
        "cost_usd": {"total": sum(costs, Decimal(0)) if costs else None, "puzzles": len(costs)},
        "reserved_for_failed_or_unknown_usd": sum((r["reserved_usd"] for r in results), Decimal(0)),
        "results": results,
    }
    text = json.dumps(summary, indent=2, default=str) + "\n"
    out = Path(processed_dir) / f"{experiment_id}_summary.json"
    if out.exists() and out.read_text(encoding="utf-8") != text:
        raise SummaryError(f"{out} exists with different content; not overwriting it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")  # same bytes on every OS
    return summary


def format_report(s: dict) -> str:
    def show(v):
        return "unknown" if v is None else v

    lines = [f"Experiment {s['experiment_id']}" + ("  [PARTIAL RUN]" if s["partial"] else "")]
    for r in s["results"]:
        lines.append(f"{r['puzzle_id']}  {r['numbers']}  {r['outcome']:<13} {r['answer']!r}"
                     + (f"  ({r['error']})" if r["error"] else "")
                     + f"  tokens={show(r['input_tokens'])}/{show(r['output_tokens'])}"
                     + f"  latency={show(r['latency_s'])}  cost={show(r['cost_usd'])}")
    c = s["counts"]
    lines.append(", ".join(f"{k}={v}" for k, v in c.items()))
    lines.append(f"success rate: {show(s['success_rate_percent'])}% "
                 f"({c['correct']}/{s['evaluated']} evaluated, {s['expected']} expected)")
    for key in ("input_tokens", "output_tokens", "latency_s"):
        lines.append(f"mean {key}: {show(s[key]['mean'])} over {s[key]['puzzles']} puzzles")
    lines.append(f"measured cost: {show(s['cost_usd']['total'])} USD over {s['cost_usd']['puzzles']} puzzles; "
                 f"reserved for failed or unknown usage: {s['reserved_for_failed_or_unknown_usd']} USD")
    return "\n".join(lines)
