"""Answer extraction for the Input-Output (IO) baseline.

Source: `Game24Task.test_output`, line 45 of
https://github.com/princeton-nlp/tree-of-thought-llm/blob/master/src/tot/tasks/game24.py#L44-L55
(Yao et al., 2023, MIT licence).
The behaviour, quirks included, is reproduced on purpose so IO results stay comparable.
"""


def extract_io_answer(response_text: str) -> str:
    return response_text.strip().split('\n')[-1].lower().replace('answer: ', '').split('=')[0]
