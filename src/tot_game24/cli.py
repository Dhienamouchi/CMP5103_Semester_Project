"""Command line entry point: tot-game24 {generate-dataset,verify-dataset,check-config,smoke-openai,pilot-io,summarize-io}."""
from __future__ import annotations

import argparse
import sys

from tot_game24.config import (ConfigError, load_api_config, load_dataset_config,
                               load_experiment_config, load_pricing_config)
from tot_game24.game24.puzzles import verify_dataset, write_dataset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tot-game24")
    ap.add_argument("command", choices=["generate-dataset", "verify-dataset", "check-config", "smoke-openai", "pilot-io", "summarize-io"])
    ap.add_argument("--confirm", action="store_true",
                    help="smoke-openai / pilot-io: acknowledge that this sends PAID requests")
    ap.add_argument("--experiment-id", help="pilot-io: a new, unused ID; summarize-io: the ID to report")
    ap.add_argument("--method", choices=["io", "cot", "tot_bfs"], default="io", help="pilot-io only")
    ap.add_argument("--breadth", type=int, default=5, help="tot_bfs beam width b")
    ap.add_argument("--n-evaluate", type=int, default=3, help="tot_bfs value samples per state")
    ap.add_argument("--config-dir", default="configs")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # model text may not fit the Windows code page
        sys.stdout.reconfigure(errors="replace")
    try:
        if a.command == "smoke-openai":
            if not a.confirm:
                print("smoke-openai sends ONE small paid request to the configured OpenAI model.\n"
                      "Nothing was sent. Re-run with --confirm to proceed.", file=sys.stderr)
                return 2
            from tot_game24.api.budget_guard import BudgetExceeded
            from tot_game24.api.openai_adapter import MissingApiKey
            from tot_game24.api.schemas import ProviderError
            from tot_game24.api.smoke import run_smoke_test
            try:
                return run_smoke_test(a.config_dir)
            except (MissingApiKey, BudgetExceeded, ProviderError) as e:
                print(f"smoke test failed: {e}", file=sys.stderr)  # messages never contain the key
                return 1
        if a.command == "pilot-io":
            return _pilot_io(a)
        if a.command == "summarize-io":
            return _summarize_io(a)
        if a.command == "check-config":
            load_api_config(f"{a.config_dir}/api.yaml")
            load_pricing_config(f"{a.config_dir}/pricing.yaml")
            load_experiment_config(f"{a.config_dir}/experiment.yaml")
            load_dataset_config(f"{a.config_dir}/dataset.yaml")
            print("configs OK")
            return 0
        cfg = load_dataset_config(f"{a.config_dir}/dataset.yaml")
        if a.command == "generate-dataset":
            puzzles, m = write_dataset(cfg)
            print(f"wrote {len(puzzles)} puzzles to {cfg.puzzles_path}; sha256={m['puzzles_sha256']}")
            return 0
        problems = verify_dataset(cfg)
        print("dataset OK: matches regeneration" if not problems else "\n".join(problems))
        return 1 if problems else 0
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2


def _pilot_io(a: argparse.Namespace) -> int:
    from tot_game24.api.budget_guard import BudgetExceeded
    from tot_game24.api.openai_adapter import MissingApiKey
    from tot_game24.api.schemas import ProviderError
    from tot_game24.experiments.pilot import load_pilot, run_pilot

    if not a.experiment_id:
        print("pilot-io needs --experiment-id <new ID>", file=sys.stderr)
        return 2
    if not a.confirm:
        pilot = load_pilot(f"{a.config_dir}/pilot_io.yaml",
                           load_dataset_config(f"{a.config_dir}/dataset.yaml"))
        print(f"pilot-io would send PAID {a.method} requests for {len(pilot.puzzle_ids)} puzzles: "
              f"{', '.join(pilot.puzzle_ids)}\nNothing was sent. Re-run with --confirm to proceed.",
              file=sys.stderr)
        return 2
    try:
        from tot_game24.methods.cot import CoTMethod
        from tot_game24.methods.tot_bfs import ToTBFSMethod
        method = {"io": lambda: None, "cot": CoTMethod,
                  "tot_bfs": lambda: ToTBFSMethod(a.breadth, a.n_evaluate)}[a.method]()
        print(f"raw results: {run_pilot(a.config_dir, a.experiment_id, method=method)}")
        return 0
    except (MissingApiKey, BudgetExceeded, ProviderError) as e:
        print(f"infrastructure failure, run stopped (not a wrong answer): {e}", file=sys.stderr)
        return 1


def _summarize_io(a: argparse.Namespace) -> int:
    from tot_game24.experiments.pilot import load_pilot
    from tot_game24.game24.puzzles import load_puzzles
    from tot_game24.reporting.summarize import SummaryError, format_report, summarize

    if not a.experiment_id:
        print("summarize-io needs --experiment-id <ID>", file=sys.stderr)
        return 2
    exp = load_experiment_config(f"{a.config_dir}/experiment.yaml")
    dataset = load_dataset_config(f"{a.config_dir}/dataset.yaml")
    pilot = load_pilot(f"{a.config_dir}/pilot_io.yaml", dataset)
    try:
        s = summarize(a.experiment_id, exp.raw_dir / f"{a.experiment_id}.jsonl", exp.cost_log_path,
                      load_puzzles(dataset.puzzles_path), pilot.puzzle_ids, exp.processed_dir)
    except SummaryError as e:
        print(f"summary error: {e}", file=sys.stderr)
        return 1
    print(format_report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
