"""Expected values follow line 45 of the authors' tasks/game24.py, quirks included."""
import pytest

from tot_game24.methods.io_extract import extract_io_answer


@pytest.mark.parametrize("response, expected", [
    pytest.param("", "", id="empty"),
    pytest.param("  \n\t\n ", "", id="whitespace-only"),
    pytest.param("Answer: (13-9)*(10-4) = 24", "(13-9)*(10-4) ", id="normal"),
    pytest.param("ANSWER: 8*3 = 24", "8*3 ", id="uppercase-prefix"),
    pytest.param("Answer:8*3 = 24", "answer:8*3 ", id="prefix-without-space-kept"),
    pytest.param("Some explanation\nAnswer: 8*3 = 24\n\n  \n", "8*3 ", id="last-line-after-strip"),
    pytest.param("Answer: 8*3 = 24 = 24", "8*3 ", id="multiple-equals"),
    pytest.param("Answer: answer: 8*3 = 24", "8*3 ", id="every-prefix-removed"),
    pytest.param("8*3 = 24", "8*3 ", id="no-prefix"),
    pytest.param("Answer: 8*3", "8*3", id="no-equals"),
    pytest.param("Answer: 8*3   = 24", "8*3   ", id="trailing-spaces-kept"),
    pytest.param("I cannot solve (this", "i cannot solve (this", id="malformed-not-repaired"),
])
def test_extract_io_answer(response, expected):
    assert extract_io_answer(response) == expected
