"""OpenAI Responses API adapter. All OpenAI-specific behaviour lives in this module.

Caching, context validation, budget checks, retries and the cost ledger stay in the
provider-independent `LLMClient`. The API key is read from the environment / .env and is
never logged, stored in the cache or included in error messages.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import openai
from dotenv import dotenv_values

from tot_game24.api.client import LLMClient
from tot_game24.api.schemas import LLMRequest, LLMResponse, ProviderError, Usage

PROVIDER = "openai"
KEY_VAR = "OPENAI_API_KEY"
_PLACEHOLDER = "your-api-key-here"


class MissingApiKey(RuntimeError):
    pass


def load_api_key(env_file: str | Path = ".env") -> str:
    """Environment variable first, then the .env file. Never echoes the value."""
    key = os.environ.get(KEY_VAR) or (dotenv_values(env_file).get(KEY_VAR) if Path(env_file).exists() else None)
    if not key or not key.strip() or key.strip() == _PLACEHOLDER:
        raise MissingApiKey(f"{KEY_VAR} is not set. Copy .env.example to .env and set it "
                            "(see README); the value is never printed.")
    return key.strip()


def _details(err: openai.OpenAIError, secret: str | None) -> str:
    """type/param/request ID of an API error, plus the message of request and rate-limit
    errors (400/404/422/429) only: authentication messages can quote key fragments. Redacted and length-capped."""
    parts = [f"{name}={value}" for name in ("type", "param", "request_id")
             if isinstance(value := getattr(err, name, None), str)]
    body = getattr(err, "body", None)
    if getattr(err, "status_code", None) in (400, 404, 422, 429) and isinstance(body, dict):
        parts.append(f"message={body.get('message')}")
    text = "; ".join(parts)
    if secret:
        text = text.replace(secret, "[redacted]")
    return re.sub(r"(sk-|org-|proj_|Bearer\s+)[^\s'\",;]*", "[redacted]", text)[:500]


def _safe_error(err: openai.OpenAIError, secret: str | None = None) -> ProviderError:
    """Build a ProviderError without str(err), which can embed key fragments."""
    status = getattr(err, "status_code", None)
    code = getattr(err, "code", None)
    msg = f"OpenAI request failed: {type(err).__name__}"
    msg += f" (HTTP {status})" if status else ""
    msg += f" [{code}]" if isinstance(code, str) else ""
    if isinstance(err, openai.APIConnectionError):  # includes timeouts
        retryable = True
    elif isinstance(err, openai.RateLimitError):
        retryable = code != "insufficient_quota"
    elif isinstance(err, openai.APIStatusError):
        retryable = status is not None and status >= 500
    else:
        retryable = False
    details = _details(err, secret)
    if "requests per day" in details:  # a daily quota will not clear within any backoff
        retryable = False
    return ProviderError(f"{msg} {{{details}}}" if details else msg, retryable)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    v = getattr(obj, name, None)
    return default if v is None else v


def _opt_int(obj: Any, name: str) -> int | None:
    """Optional integer field; None when absent (never defaulted to 0)."""
    v = getattr(obj, name, None) if obj is not None else None
    return None if v is None else int(v)


def _parse_usage(u: Any) -> Usage:
    d = getattr(u, "input_tokens_details", None)
    wd = getattr(d, "cache_write_tokens_details", None) if d is not None else None
    return Usage(
        input_tokens=int(u.input_tokens), output_tokens=int(u.output_tokens),
        cached_tokens=_opt_int(d, "cached_tokens"), cache_write_tokens=_opt_int(d, "cache_write_tokens"),
        ttl_30m_tokens=_opt_int(wd, "ttl_30m_tokens"), ttl_12h_tokens=_opt_int(wd, "ttl_12h_tokens"),
        reasoning_tokens=_opt_int(getattr(u, "output_tokens_details", None), "reasoning_tokens"))


class OpenAIClient(LLMClient):
    def __init__(self, cfg, pricing, cache, tracker, guard, *, api_key: str | None = None,
                 sdk_client: Any = None, **kw):
        super().__init__(cfg, pricing, cache, tracker, guard, **kw)
        if cfg.provider != PROVIDER:
            raise ValueError(f"OpenAIClient needs provider '{PROVIDER}', config has {cfg.provider!r}")
        # SDK retries are disabled: LLMClient retries so every attempt passes the budget guard.
        self._sdk = sdk_client or openai.OpenAI(api_key=api_key or load_api_key(),
                                                base_url=cfg.base_url, max_retries=0,
                                                timeout=cfg.timeout_s)

    def _send(self, request: LLMRequest) -> LLMResponse:
        if (request.provider, request.model, request.base_url) != (
                PROVIDER, self.cfg.model, self.cfg.base_url):
            raise ValueError("request does not match the configured OpenAI provider/model/base_url")
        kwargs: dict[str, Any] = dict(
            model=request.model,
            input=[{"role": m.role, "content": m.content} for m in request.messages],
            max_output_tokens=request.max_output_tokens,
            store=False,  # Disable Responses API object storage.
            # This does not guarantee zero provider-side data retention.
        )
        effort = request.params.get("reasoning_effort")
        if effort:
            kwargs["reasoning"] = {"effort": effort}  # reasoning models: no sampling temperature
        else:
            kwargs["temperature"] = request.temperature
        ttl = request.params.get("prompt_cache_ttl")
        if ttl:
            if ttl not in ("30m", "12h"):
                raise ValueError(f"unsupported prompt_cache_ttl {ttl!r}")
            kwargs["prompt_cache_options"] = {"mode": "implicit", "ttl": ttl}
        if "top_p" in request.params:
            kwargs["top_p"] = request.params["top_p"]
        try:
            r = self._sdk.responses.create(**kwargs)
        except openai.OpenAIError as e:
            raise _safe_error(e, getattr(self._sdk, "api_key", None)) from None  # from None: drop the original (may hold key text)
        return self._to_response(r)

    @staticmethod
    def _to_response(r: Any) -> LLMResponse:
        status = _get(r, "status", "completed")
        if status == "failed" or status in ("cancelled", "queued", "in_progress"):
            err = _get(r, "error")
            code = _get(err, "code", "unknown") if err is not None else "unknown"
            raise ProviderError(f"OpenAI response status '{status}' [{code}]", retryable=status == "failed")
        u = _get(r, "usage")
        usage = None if u is None else _parse_usage(u)
        text = _get(r, "output_text", "")
        if status == "incomplete":
            reason = _get(_get(r, "incomplete_details"), "reason", "unknown")
            finish = "length" if reason == "max_output_tokens" else f"incomplete:{reason}"
        elif not text.strip():
            finish = "empty"  # completed but no visible text (e.g. only reasoning / refusal)
        else:
            finish = "stop"
        raw = {"id": _get(r, "id"), "status": status,
               "reasoning_tokens": usage.reasoning_tokens if usage else None}
        return LLMResponse(text, finish, usage, raw)
