import pytest

from tot_game24.methods.io_prompt import PROMPT_VERSION, STANDARD_PROMPT, build_io_prompt

# Independent copy of the authors' `standard_prompt`: it must not be imported from the code under test.
ORIGINAL = """Use numbers and basic arithmetic operations (+ - * /) to obtain 24.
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
"""


def test_inserts_four_numbers():
    assert build_io_prompt([1, 3, 4, 9]) == ORIGINAL.replace("{input}", "1 3 4 9")


def test_sorts_numbers_ascending():
    assert build_io_prompt((13, 2, 9, 4)).endswith("Input: 2 4 9 13\n")


def test_preserves_duplicates():
    assert build_io_prompt([8, 1, 8, 1]).endswith("Input: 1 1 8 8\n")


def test_does_not_modify_callers_list():
    numbers = [9, 4, 1, 3]
    build_io_prompt(numbers)
    assert numbers == [9, 4, 1, 3]


@pytest.mark.parametrize("numbers", [[1, 2, 3], [1, 2, 3, 4, 5]])
def test_rejects_wrong_count(numbers):
    with pytest.raises(ValueError):
        build_io_prompt(numbers)


@pytest.mark.parametrize("bad", [True, False, 1.0, 2.5, "1"])
def test_rejects_non_int(bad):
    with pytest.raises(TypeError):
        build_io_prompt([bad, 2, 3, 4])


def test_template_matches_original():
    assert STANDARD_PROMPT == ORIGINAL


def test_template_has_exactly_one_placeholder():
    assert STANDARD_PROMPT.count("{input}") == 1


def test_keeps_single_final_newline():
    prompt = build_io_prompt([1, 3, 4, 9])
    assert prompt.endswith("9\n") and not prompt.endswith("\n\n")


def test_prompt_version():
    assert PROMPT_VERSION == "io-5shot-v1"
