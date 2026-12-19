"""Persistent on-disk response cache (one JSON file per request key)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from tot_game24.api.schemas import CallContext, LLMRequest, LLMResponse, Usage


def cache_key(req: LLMRequest, ctx: CallContext) -> str:
    """SHA-256 over every request field plus the experimental context (experiment, method,
    puzzle, repetition, seed, prompt version). Same run => same key (rerun reuses its cache);
    a different repetition/seed/method/... => a different key, so repetitions stay independent.
    Also used as the cost ledger's request_id. The context is mandatory and validated."""
    ctx.validate()
    payload = {
        "provider": req.provider,
        "base_url": req.base_url,
        "model": req.model,
        "messages": [asdict(m) for m in req.messages],
        "temperature": req.temperature,
        "max_output_tokens": req.max_output_tokens,
        "params": req.params,
        "sample_index": req.sample_index,
        "context": asdict(ctx),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, req: LLMRequest, ctx: CallContext) -> LLMResponse | None:
        p = self._path(cache_key(req, ctx))
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # missing or corrupt entry == miss
        usage = Usage(**d["usage"]) if d.get("usage") else None
        return LLMResponse(d["text"], d["finish_reason"], usage, d.get("raw", {}))

    def put(self, req: LLMRequest, resp: LLMResponse, ctx: CallContext) -> bool:
        """Store only complete, successful responses. Returns whether it was stored."""
        if not resp.complete:
            return False
        p = self._path(cache_key(req, ctx))
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(resp), sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)  # atomic: no half-written entries
        return True
