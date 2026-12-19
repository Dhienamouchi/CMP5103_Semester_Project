from fractions import Fraction

import pytest

from tot_game24.game24.validator import ErrorCategory as E, validate_expression

N = [4, 9, 10, 13]


def check(expr, nums=N):
    return validate_expression(expr, nums)


def test_correct():
    r = check("(10 - 4) * (13 - 9)")
    assert r.valid and r.value == Fraction(24) and r.error is None


def test_exact_rational_value():
    assert validate_expression("8 / (3 - 8 / 3)", [3, 3, 8, 8]).valid


def test_incorrect_arithmetic():
    r = check("(10 - 4) * (13 - 9) + 1")
    assert not r.valid and r.error == E.WRONG_NUMBERS
    r = check("4 + 9 + 10 + 13")
    assert r.error == E.WRONG_VALUE and r.value == 36


def test_number_reused():
    r = check("4 * 4 * 9 * 13")
    assert r.error == E.WRONG_NUMBERS and "extra" in r.message


def test_number_omitted():
    assert check("(13 - 9) * 6").error == E.WRONG_NUMBERS
    assert check("4 * 9").error == E.WRONG_NUMBERS


def test_duplicate_input_values_are_separate_occurrences():
    nums = [3, 3, 8, 8]
    assert validate_expression("8 / (3 - 8 / 3)", nums).valid
    assert validate_expression("8 / (3 - 8)", nums).error == E.WRONG_NUMBERS  # one 3 and one 8 missing
    assert validate_expression("3 * 8 * 3 * 8", nums).error == E.WRONG_VALUE


@pytest.mark.parametrize("expr", ["4 +", "((4 + 9)", "4 9 10 13", "4 + * 9"])
def test_invalid_syntax(expr):
    assert check(expr).error == E.SYNTAX


@pytest.mark.parametrize("expr", ["4 ** 9 * 10 * 13", "4 // 9 + 10 * 13", "4 % 9 + 10 + 13",
                                  "-4 + 9 + 10 + 13", "abs(4) + 9 + 10 + 13", "x + 9 + 10 + 13",
                                  "[4, 9, 10, 13]", "4 if 9 else 10", "(4).real * 9 * 10 * 13",
                                  "__import__('os').system('x')"])
def test_unsupported_operations(expr):
    assert check(expr).error == E.UNSUPPORTED_OPERATION


@pytest.mark.parametrize("expr", ["4.0 + 9 + 10 + 13", "'4' + 9 + 10 + 13", "True + 9 + 10 + 13"])
def test_unsupported_literals(expr):
    assert check(expr).error == E.UNSUPPORTED_LITERAL


def test_division_by_zero():
    r = validate_expression("(10 / (4 - 4)) * 13", [4, 4, 10, 13])
    assert r.error == E.DIVISION_BY_ZERO


@pytest.mark.parametrize("expr", ["", "   ", "\n"])
def test_empty(expr):
    assert check(expr).error == E.EMPTY


def test_malformed_and_hostile_inputs():
    assert check("(" * 5000 + "4" + ")" * 5000).error in (E.SYNTAX, E.TOO_LONG)
    assert check("4" * 300).error == E.TOO_LONG
    assert check("4\x00 + 9").error == E.SYNTAX
    assert check(None).error == E.EMPTY
