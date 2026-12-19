"""Build results/ from the real run outputs: tables, a sensitivity analysis and copies of the data.

    python scripts/make_results.py

No API calls. Everything is computed from results/data (committed). New runs in outputs/raw are first
added to it; nothing there is ever removed or replaced."""
import hashlib
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from tot_game24.api.cost_tracker import CostTracker
from tot_game24.config import load_dataset_config
from tot_game24.experiments.pilot import load_pilot
from tot_game24.game24.puzzles import load_puzzles
from tot_game24.game24.validator import validate_expression
from tot_game24.reporting.summarize import summarize

OUT, LIVE = Path("results"), Path("outputs/raw")
DATA = OUT / "data"
# configuration name -> experiment-ID prefix pattern. io-pilot-01 stopped early and is reported apart.
GROUPS = {"IO": r"io-pilot-02", "CoT": r"cot-01|cot-fill-\d+", "ToT b=1": r"tot-b1-\d+",
          "ToT b=5": r"tot-b5-\d+"}
PAPER = {"IO": "7.3%", "CoT": "4.0%", "ToT b=1": "45%", "ToT b=5": "74%"}
BANDS = ("hard", "medium", "easy")


def lenient(text: str) -> str:
    """Sensitivity check only: the LAST four-number expression in a reply, after undoing Markdown
    and typographic operators. It never searches for a correct one."""
    for a, b in (("**", ""), ("\\times", "*"), ("\u00d7", "*"), ("\u00f7", "/"), ("\u2212", "-"),
                 ("\u2013", "-"), ("\\div", "/")):
        text = text.replace(a, b)
    found = [m.strip() for m in re.findall(r"[0-9(][0-9+\-*/() ]*[0-9)]", text)]
    found = [m for m in found if len(re.findall(r"\d+", m)) == 4]
    return found[-1] if found else ""


def add_live_runs(live: Path, data: Path) -> None:
    """Add new records from `live` to the committed copies. Append-only: committed lines are never
    dropped, and a result file that disagrees with its committed copy stops the script."""
    writes = {}
    for f in sorted(live.glob("*.jsonl")):
        old = data / f.name
        have = old.read_text(encoding="utf-8").splitlines() if old.exists() else []
        new = f.read_text(encoding="utf-8").splitlines()
        if f.name == "cost_log.jsonl":
            seen = set(have)
            merged = have + [line for line in new if line not in seen]
        elif new[:len(have)] == have:
            merged = new
        elif have[:len(new)] == new:
            continue  # the committed copy is ahead
        else:
            sys.exit(f"{f} differs from {old}; nothing was changed. Use a new experiment ID.")
        if merged != have:
            writes[old] = merged
    data.mkdir(parents=True, exist_ok=True)
    for path, lines in writes.items():
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def sync_tables(report: Path, tables: list[str]) -> None:
    text = report.read_text(encoding="utf-8")
    for tag, title in (("RESULTS", "1. Accuracy"), ("BANDS", "2. By difficulty"), ("SENSITIVITY", "3. Extension"),
                       ("LEDGER", "4. Every ledger"), ("PUZZLES", "5. Per-puzzle")):
        start = next(i for i, line in enumerate(tables) if line.startswith(f"## Table {title}")) + 2
        block = "\n".join([f"<!-- {tag} -->", "", *tables[start:tables.index("", start)], "", f"<!-- /{tag} -->"])
        text = re.sub(rf"<!-- {tag} -->(?:.*?<!-- /{tag} -->)?", lambda _: block, text, flags=re.S)
    report.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    if not (DATA / "cost_log.jsonl").exists():
        sys.exit(f"{DATA / 'cost_log.jsonl'} is missing; run from the project root. Nothing was changed.")
    add_live_runs(LIVE, DATA)
    ds = load_dataset_config("configs/dataset.yaml")
    puzzles = load_puzzles(ds.puzzles_path)
    by_id = {p.id: p for p in puzzles}
    ids = load_pilot("configs/pilot_io.yaml", ds).puzzle_ids
    labels = json.loads(ds.manifest_path.read_text())["difficulty"]["band_of_puzzle"]
    ledger = CostTracker(DATA / "cost_log.jsonl").records

    main_rows, band_rows, detail, sens_rows = [], [], [], []
    for name, pattern in GROUPS.items():
        found: dict[str, tuple[dict, dict]] = {}
        for raw in sorted(DATA.glob("*.jsonl")):
            if not re.fullmatch(pattern, raw.stem):
                continue
            rows = {json.loads(l)["puzzle_id"]: json.loads(l) for l in raw.read_text().splitlines() if l.strip()}
            summary = summarize(raw.stem, raw, DATA / "cost_log.jsonl", puzzles, ids, OUT / "summaries" / raw.stem)
            for r in summary["results"]:
                if r["puzzle_id"] in rows and r["puzzle_id"] not in found:  # first result counts
                    found[r["puzzle_id"]] = (r, {**rows[r["puzzle_id"]], "source": raw.stem})
        n = len(found)
        if not n:
            main_rows.append(f"| {name} | not run | - | - | - | - | - | {PAPER[name]} |")
            continue
        res = [r for r, _ in found.values()]
        count = lambda k: sum(r["outcome"] == k for r in res)
        mean = lambda k: sum(float(r[k]) for r in res if r[k] is not None) / max(1, sum(r[k] is not None for r in res))
        cost = sum(Decimal(r["cost_usd"]) for r in res if r["cost_usd"] is not None)
        acc = f"{count('correct')}/{n} ({100 * count('correct') / n:.0f}%)"
        if name.startswith("ToT"):
            acc += f"; any of b: {sum(bool(r['any_candidate_correct']) for r in res)}/{n}"
        main_rows.append(f"| {name} | {acc} | {count('incorrect')} | {count('incomplete')} | {len(ids) - n} | "
                         f"{mean('input_tokens'):.0f} / {mean('output_tokens'):.0f} | {mean('latency_s'):.2f} | {PAPER[name]} |")
        cells = []
        for band in BANDS:
            sub = [r for r in res if labels[r["puzzle_id"]] == band]
            cells.append(f"{sum(r['outcome'] == 'correct' for r in sub)}/{len(sub)}")
        band_rows.append(f"| {name} | {' | '.join(cells)} | ${cost:.6f} |")
        ok_lenient = 0
        for pid in ids:
            if pid not in found:
                detail.append(f"| {name} | {pid} | {labels[pid]} | {by_id[pid].numbers} | not evaluated | | |")
                continue
            r, row = found[pid]
            answer = (r["answer"] or "").strip().replace("|", "\\|")
            detail.append(f"| {name} | {pid} | {labels[pid]} | {by_id[pid].numbers} | {r['outcome']} | "
                          f"`{answer[:60]}` | {r['error'] or ''} |")
            text = row["trace"].get("response_text") or r["answer"] or ""
            ok_lenient += validate_expression(lenient(text), by_id[pid].numbers, 24).valid
        if not name.startswith("ToT"):
            sens_rows.append(f"| {name} | {count('correct')}/{n} | {ok_lenient}/{n} |")

    totals = defaultdict(lambda: [0, 0, 0, 0, 0.0, Decimal(0), Decimal(0)])
    for r in ledger:
        t = totals[r.experiment_id]
        t[0] += 1
        t[1] += r.status == "error"
        measured = r.provider_cost_usd if r.provider_cost_usd is not None else r.estimated_cost_usd
        t[2] += r.input_tokens or 0
        t[3] += r.output_tokens or 0
        t[4] += r.latency_s or 0
        t[5] += measured or Decimal(0)
        t[6] += r.charge if measured is None else Decimal(0)
    total = [sum((v[i] for v in totals.values()), Decimal(0) if i > 4 else 0) for i in range(7)]
    ledger_rows = [f"| {k} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | {v[4]:.1f} | {v[5]:.6f} | {v[6]:.6f} |"
                   for k, v in [*totals.items(), ("**Total**", total)]]

    tables = ["# Results (generated by scripts/make_results.py)", "",
              "Reproduced results are on 10 puzzles of this project's dataset with `gpt-6-luna`, one sample "
              "per puzzle. The paper column is GPT-4 on 100 other puzzles and is **not** comparable directly.", "",
              "## Table 1. Accuracy", "",
              "| Method | Ours: correct / evaluated | Incorrect | Incomplete | Not evaluated | Mean tokens in/out | Mean API s | Paper (GPT-4) |",
              "|---|---|---|---|---|---|---|---|", *main_rows, "",
              "## Table 2. By difficulty (correct / evaluated) and measured cost", "",
              "| Method | Hard | Medium | Easy | Cost |", "|---|---|---|---|---|", *band_rows, "",
              "## Table 3. Extension: sensitivity to answer extraction", "",
              "| Method | Authors' extraction | Lenient extraction |", "|---|---|---|", *sens_rows, "",
              "## Table 4. Every ledger entry (rejected attempts included)", "",
              "| Experiment | Calls | Errors | Tokens in | Tokens out | API s | Measured cost USD | Reserved for errors USD |",
              "|---|---|---|---|---|---|---|---|", *ledger_rows, "",
              "## Table 5. Per-puzzle outcomes", "",
              "| Method | Puzzle | Band | Numbers | Outcome | Answer | Error |", "|---|---|---|---|---|---|---|", *detail, ""]
    (OUT / "tables.md").write_text("\n".join(tables), encoding="utf-8", newline="\n")

    for report in (Path("docs/REPORT.md"), Path("docs/REPORT_FINAL.md")):
        if report.exists():  # keep each report's marked tables identical to the generated ones
            sync_tables(report, tables)

    sums = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  data/{f.name}" for f in sorted(DATA.glob("*"))]
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print((OUT / "tables.md").read_text(encoding="utf-8")[:3500].encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
