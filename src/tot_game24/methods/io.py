"""Input-Output (IO) prompting method: one call per puzzle, no validation or correction."""
from dataclasses import replace

from tot_game24.api.client import request_from_config
from tot_game24.api.schemas import ChatMessage
from tot_game24.config import ApiConfig
from tot_game24.methods.base import Method, MethodResult
from tot_game24.methods.io_extract import extract_io_answer
from tot_game24.methods.io_prompt import PROMPT_VERSION, build_io_prompt

IO_MAX_OUTPUT_TOKENS = 128


def io_config(cfg: ApiConfig) -> ApiConfig:
    """IO-only copy of the shared settings. "none" (not None) also stops temperature being sent."""
    return replace(cfg, reasoning_effort="none", max_output_tokens=IO_MAX_OUTPUT_TOKENS)


class IOMethod(Method):
    name = "io"
    prompt_version = PROMPT_VERSION
    config = staticmethod(io_config)

    def solve(self, puzzle, client, ctx) -> MethodResult:
        if ctx.prompt_version != PROMPT_VERSION:
            raise ValueError(f"IO needs prompt_version {PROMPT_VERSION!r}, got {ctx.prompt_version!r}")
        message = ChatMessage("user", build_io_prompt(puzzle.numbers))
        request = request_from_config(io_config(client.cfg), (message,))
        response = client.complete(request, ctx)
        answer = extract_io_answer(response.text) if response.complete else None
        trace = {
            "prompt_version": ctx.prompt_version,
            "response_text": response.text,
            "finish_reason": response.finish_reason,
            "complete": response.complete,
            "reasoning_effort": request.params["reasoning_effort"],
            "temperature": None,  # not sent with reasoning; request.temperature would mislead
            "max_output_tokens": request.max_output_tokens,
            "raw": response.raw,
        }
        return MethodResult(answer, trace)
