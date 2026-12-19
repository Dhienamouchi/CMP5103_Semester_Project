"""One-off record of how results/data/tot-probe-replies.json was made. No API calls.

It needs outputs/cache/ from the original machine, which is not committed. Only the reply text and
request identifiers are copied; provider response IDs are left out."""
import json
from pathlib import Path
from tot_game24.api.cache import cache_key
from tot_game24.api.client import request_from_config
from tot_game24.api.schemas import CallContext, ChatMessage
from tot_game24.config import load_api_config
from tot_game24.methods.cot import reasoning_free_config
from tot_game24.methods.tot_bfs import propose_prompt, value_prompt

cfg = reasoning_free_config(load_api_config("configs/api.yaml"))
ledger = [json.loads(l) for l in open("results/data/cost_log.jsonl", encoding="utf-8")]
rows = {r["request_id"]: r for r in ledger if r["experiment_id"].startswith("tot") and r["status"] != "error"}
cached = {k: json.loads(Path(f"outputs/cache/{k}.json").read_text(encoding="utf-8")) for k in rows}
x = "4 4 4 7"
prompts = {propose_prompt(x, ""): ("propose", "")}
for d in cached.values():
    for line in d["text"].split("\n"):
        prompts.setdefault(value_prompt(x, line + "\n"), ("value", line))
out = []
for key, r in rows.items():
    ctx = CallContext(**{k: r[k] for k in ("experiment_id", "method", "puzzle_id", "repetition", "seed", "prompt_version")})
    match = [(kind, state) for p, (kind, state) in prompts.items()
             if cache_key(request_from_config(cfg, (ChatMessage("user", p),), sample_index=r["sample_index"]), ctx) == key]
    assert len(match) == 1, (key, match)
    kind, state = match[0]
    out.append({"experiment_id": r["experiment_id"], "puzzle_id": r["puzzle_id"], "timestamp": r["timestamp"],
                "request_id": key, "kind": kind, "state": state, "sample_index": r["sample_index"],
                "text": cached[key]["text"]})
out.sort(key=lambda o: o["timestamp"])
Path("results/data/tot-probe-replies.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
for o in out:
    print(o["experiment_id"], o["kind"], o["sample_index"], ascii(o["state"]), ascii(o["text"][-60:]))
