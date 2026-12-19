"""Tree-of-Thoughts breadth-first search for Game of 24, ported from src/tot/methods/bfs.py and
src/tot/tasks/game24.py of https://github.com/princeton-nlp/tree-of-thought-llm (MIT licence).

Four levels (three operations, then the final expression), one "propose" call per state, a
"value" evaluation per new state (sure / likely / impossible, sampled `n_evaluate` times) and
greedy selection of the best `breadth` states. Differences from the original: the model, no
temperature parameter, and independent evaluator samples are separate requests."""
from tot_game24.api.client import request_from_config
from tot_game24.api.schemas import ChatMessage
from tot_game24.methods.base import Method, MethodResult
from tot_game24.methods.cot import reasoning_free_config
from tot_game24.methods.io_extract import extract_io_answer
from tot_game24.methods.tot_prompts import (COT_PROMPT, PROPOSE_PROMPT, VALUE_LAST_STEP_PROMPT,
                                            VALUE_PROMPT)

STEPS = 4
VALUE_MAP = {"impossible": 0.001, "likely": 1, "sure": 20}


def current_numbers(y: str) -> str:
    last_line = y.strip().split("\n")[-1]
    return last_line.split("left: ")[-1].split(")")[0]


def propose_prompt(x: str, y: str) -> str:
    numbers = current_numbers(y if y else x)
    return COT_PROMPT.format(input=x) + "Steps:" + y if numbers == "24" else PROPOSE_PROMPT.format(input=numbers)


def value_prompt(x: str, y: str) -> str:
    last_line = y.strip().split("\n")[-1]
    if "left: " not in last_line:  # last step
        return VALUE_LAST_STEP_PROMPT.format(input=x, answer=last_line.lower().replace("answer: ", ""))
    return VALUE_PROMPT.format(input=current_numbers(y))


def value_of(y: str, outputs: list[str]) -> float:
    if len(y.strip().split("\n")) == 4 and "answer" not in y.lower():
        return 0
    names = [o.split("\n")[-1] for o in outputs]
    return sum(v * names.count(name) for name, v in VALUE_MAP.items())


class ToTBFSMethod(Method):
    name = "tot_bfs"
    prompt_version = "tot-authors-v1"
    config = staticmethod(reasoning_free_config)

    def __init__(self, breadth: int = 5, n_evaluate: int = 3):
        if breadth < 1 or n_evaluate < 1:
            raise ValueError("breadth and n_evaluate must be at least 1")
        self.breadth, self.n_evaluate = breadth, n_evaluate

    def solve(self, puzzle, client, ctx) -> MethodResult:
        cfg = self.config(client.cfg)
        x = " ".join(map(str, sorted(puzzle.numbers)))
        stats = {"calls": 0, "incomplete_calls": 0}

        def call(prompt: str, sample: int = 0) -> str:
            response = client.complete(
                request_from_config(cfg, (ChatMessage("user", prompt),), sample_index=sample), ctx)
            stats["calls"] += 1
            stats["incomplete_calls"] += not response.complete
            return response.text or ""

        cache: dict[str, float] = {}  # value prompt -> value, as the original's value_cache

        def value(y: str) -> float:
            prompt = value_prompt(x, y)
            if prompt not in cache:
                cache[prompt] = value_of(y, [call(prompt, i) for i in range(self.n_evaluate)])
            return cache[prompt]

        ys, steps = [""], []
        for _ in range(STEPS):
            new_ys = [y + line + "\n" for y in ys for line in call(propose_prompt(x, y)).split("\n")]
            seen: set[str] = set()
            values = []
            for y in new_ys:
                values.append(0 if y in seen else value(y))  # duplicates are worth nothing
                seen.add(y)
            best = sorted(range(len(new_ys)), key=values.__getitem__, reverse=True)[:self.breadth]
            ys = [new_ys[i] for i in best]
            steps.append({"proposed": len(new_ys), "selected": ys, "values": [values[i] for i in best]})

        candidates = [extract_io_answer(y) for y in ys]
        return MethodResult(candidates[0], {
            "breadth": self.breadth, "n_evaluate": self.n_evaluate, "candidates": candidates,
            "steps": steps, **stats, "reasoning_effort": "none", "temperature": None,
            "max_output_tokens": cfg.max_output_tokens})
