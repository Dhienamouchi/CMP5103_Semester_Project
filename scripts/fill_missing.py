"""Finish a partial run under new IDs, one puzzle per ID, waiting out a daily request quota.

    python scripts/fill_missing.py <source-id> <prefix> <deadline HH:MM>

Only puzzles with no result in <source-id> are sent, with the CoT method."""
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from tot_game24.config import load_dataset_config
from tot_game24.experiments.pilot import load_pilot, run_pilot
from tot_game24.methods.cot import CoTMethod, reasoning_free_config


class OneTry(CoTMethod):
    config = staticmethod(lambda cfg: replace(reasoning_free_config(cfg), max_retries=0))


source, prefix, deadline = sys.argv[1:4]
ids = load_pilot("configs/pilot_io.yaml", load_dataset_config("configs/dataset.yaml")).puzzle_ids
done = {json.loads(line)["puzzle_id"] for line in Path(f"outputs/raw/{source}.jsonl").read_text().splitlines()}
missing = [i for i in ids if i not in done]
attempt = 0
while missing and datetime.now().strftime("%H:%M") < deadline:
    attempt += 1
    raw = run_pilot("configs", f"{prefix}-{attempt:02d}", method=OneTry(), puzzle_ids=(missing[0],))
    if raw.exists():
        print("filled", missing.pop(0), "as", raw.stem, flush=True)
    else:
        time.sleep(600)
print("still missing:", missing)
