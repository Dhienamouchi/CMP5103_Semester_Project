"""Prompt for the Input-Output (IO) baseline: five-shot Game of 24.

Source: `standard_prompt` in src/tot/prompts/game24.py of
https://github.com/princeton-nlp/tree-of-thought-llm (Yao et al., 2023, MIT licence).
The text must stay identical to the original; any change requires a new PROMPT_VERSION.
"""
PROMPT_VERSION = "io-5shot-v1"

STANDARD_PROMPT = '''Use numbers and basic arithmetic operations (+ - * /) to obtain 24.
Input: 4 4 6 8
Answer: (4 + 8) * (6 - 4) = 24
Input: 2 9 10 12
Answer: 2 * 12 * (10 - 9) = 24
Input: 4 9 10 13
Answer: (13 - 9) * (10 - 4) = 24
Input: 1 4 8 8
Answer: (8 / 4 + 1) * 8 = 24
Input: 5 5 5 9
Answer: 5 + 5 + 5 + 9 = 24
Input: {input}
'''


def build_io_prompt(numbers) -> str:
    numbers = list(numbers)
    if len(numbers) != 4:
        raise ValueError(f"expected exactly 4 numbers, got {len(numbers)}")
    if any(type(n) is not int for n in numbers):
        raise TypeError(f"numbers must be int, got {numbers!r}")
    return STANDARD_PROMPT.replace("{input}", " ".join(map(str, sorted(numbers))))
