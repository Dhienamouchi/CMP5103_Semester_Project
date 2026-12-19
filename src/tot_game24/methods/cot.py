"""Chain-of-Thought (CoT) baseline: one call with the authors' five-shot reasoning prompt."""
from dataclasses import replace

from tot_game24.api.client import request_from_config
from tot_game24.api.schemas import ChatMessage
from tot_game24.config import ApiConfig
from tot_game24.methods.base import Method, MethodResult
from tot_game24.methods.io_extract import extract_io_answer
from tot_game24.methods.tot_prompts import COT_PROMPT


def reasoning_free_config(cfg: ApiConfig) -> ApiConfig:
    """Shared by CoT and ToT: no hidden reasoning, the authors' 1000-token reply limit, and a
    larger input bound (the client compares it with the prompt's size in bytes)."""
    return replace(cfg, reasoning_effort="none", max_output_tokens=1000, max_input_tokens=4000,
                   max_retries=8, retry_backoff_s=1.0)  # waits 1..128 s: rides out rate limits


class CoTMethod(Method):
    name = "cot"
    prompt_version = "cot-authors-v1"
    config = staticmethod(reasoning_free_config)

    def solve(self, puzzle, client, ctx) -> MethodResult:
        x = " ".join(map(str, sorted(puzzle.numbers)))
        request = request_from_config(self.config(client.cfg),
                                      (ChatMessage("user", COT_PROMPT.format(input=x)),))
        response = client.complete(request, ctx)
        answer = extract_io_answer(response.text) if response.complete else None
        return MethodResult(answer, {
            "response_text": response.text, "finish_reason": response.finish_reason,
            "complete": response.complete, "reasoning_effort": "none", "temperature": None,
            "max_output_tokens": request.max_output_tokens})
