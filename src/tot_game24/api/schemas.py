"""Provider-independent request/response types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMRequest:
    provider: str
    base_url: str
    model: str
    messages: tuple[ChatMessage, ...]
    temperature: float
    max_output_tokens: int
    # Extra generation settings (top_p, provider seed, ...). Part of the cache key.
    params: dict[str, Any] = field(default_factory=dict)
    # Distinguishes independent samples of an otherwise identical request (e.g. self-consistency).
    sample_index: int = 0


@dataclass(frozen=True)
class Usage:
    """Token usage as reported by the provider. Optional fields are None when the provider did
    not report them (never guessed). Cached/cache-write tokens are subsets of input_tokens;
    reasoning tokens are a subset of output_tokens."""
    input_tokens: int
    output_tokens: int
    provider_cost_usd: str | None = None  # decimal string, only if the provider itself reports a cost
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    ttl_30m_tokens: int | None = None     # cache writes with 30-minute retention
    ttl_12h_tokens: int | None = None     # cache writes with 12-hour retention
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    text: str | None
    # Adapters normalise provider values to "stop" (finished) | "length" | "error" | other.
    finish_reason: str
    usage: Usage | None = None  # None when the provider reported no usage
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """Only complete responses are ever cached."""
        return self.text is not None and self.finish_reason == "stop"


class ContextError(ValueError):
    """Raised when a CallContext is missing required experimental fields."""


@dataclass(frozen=True)
class CallContext:
    """Experimental identity of a call. Part of the cache key and the cost log; every
    field is required (None / empty string is rejected; 0 is a valid repetition or seed)."""
    experiment_id: str | None = None
    puzzle_id: str | None = None
    repetition: int | None = None
    method: str | None = None
    seed: int | None = None
    prompt_version: str | None = None

    def validate(self) -> "CallContext":
        missing = [k for k, v in asdict(self).items() if v is None or (isinstance(v, str) and not v.strip())]
        if missing:
            raise ContextError(f"incomplete experimental context; missing/empty: {missing}")
        return self


class ProviderError(RuntimeError):
    """Raised by provider adapters for failed requests (network, HTTP, rate limit...).
    `retryable=False` marks errors a retry cannot fix (bad credentials, invalid request, quota).
    Messages and diagnostic fields must never contain credentials."""

    def __init__(self, message: str, retryable: bool = True, *, http_status: int | None = None,
                 error_class: str | None = None, error_type: str | None = None,
                 error_code: str | None = None, error_param: str | None = None,
                 provider_request_id: str | None = None):
        super().__init__(message)
        self.retryable = retryable
        # Keys match the CostRecord fields of the same names.
        self.diagnostics = dict(http_status=http_status, error_class=error_class, error_type=error_type,
                                error_code=error_code, error_param=error_param,
                                provider_request_id=provider_request_id)
