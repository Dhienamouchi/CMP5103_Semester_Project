"""Safe, independent answer validator. Never uses eval(); walks an allow-listed AST."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Sequence

MAX_EXPRESSION_CHARS = 200


class ErrorCategory(str, Enum):
    EMPTY = "empty"
    TOO_LONG = "too_long"
    SYNTAX = "syntax"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    UNSUPPORTED_LITERAL = "unsupported_literal"
    WRONG_NUMBERS = "wrong_numbers"
    DIVISION_BY_ZERO = "division_by_zero"
    WRONG_VALUE = "wrong_value"


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    value: Fraction | None = None
    error: ErrorCategory | None = None
    message: str = ""


class _Reject(Exception):
    def __init__(self, category: ErrorCategory, message: str):
        self.category, self.message = category, message


_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
}


def _check_and_collect(node: ast.AST, used: list[int]) -> None:
    """Structural pass: allow-list nodes, collect integer literals."""
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            raise _Reject(ErrorCategory.UNSUPPORTED_OPERATION,
                          f"operator {type(node.op).__name__} is not allowed (use + - * /)")
        _check_and_collect(node.left, used)
        _check_and_collect(node.right, used)
    elif isinstance(node, ast.Constant):
        if type(node.value) is not int:  # rejects float, bool, str, None, complex
            raise _Reject(ErrorCategory.UNSUPPORTED_LITERAL,
                          f"literal {node.value!r} is not an integer")
        used.append(node.value)
    else:
        raise _Reject(ErrorCategory.UNSUPPORTED_OPERATION,
                      f"{type(node).__name__} is not allowed")


def _eval(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    a, b = _eval(node.left), _eval(node.right)
    if isinstance(node.op, ast.Div):
        if b == 0:
            raise _Reject(ErrorCategory.DIVISION_BY_ZERO, "division by zero")
        return a / b
    return _BINOPS[type(node.op)](a, b)


def validate_expression(expression: str, numbers: Sequence[int], target: int = 24) -> ValidationResult:
    def fail(cat: ErrorCategory, msg: str, value: Fraction | None = None) -> ValidationResult:
        return ValidationResult(False, value, cat, msg)

    if not isinstance(expression, str) or not expression.strip():
        return fail(ErrorCategory.EMPTY, "expression is empty")
    if len(expression) > MAX_EXPRESSION_CHARS:
        return fail(ErrorCategory.TOO_LONG, f"expression exceeds {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        return fail(ErrorCategory.SYNTAX, f"cannot parse expression: {e}")

    used: list[int] = []
    try:
        _check_and_collect(tree.body, used)
        if Counter(used) != Counter(numbers):
            c_used, c_need = Counter(used), Counter(numbers)
            extra = sorted((c_used - c_need).elements())
            missing = sorted((c_need - c_used).elements())
            return fail(ErrorCategory.WRONG_NUMBERS,
                        f"each input must be used exactly once; extra={extra}, missing={missing}")
        value = _eval(tree.body)
    except _Reject as r:
        return fail(r.category, r.message)
    except RecursionError:
        return fail(ErrorCategory.SYNTAX, "expression nested too deeply")

    if value != target:
        return fail(ErrorCategory.WRONG_VALUE, f"evaluates to {value}, not {target}", value)
    return ValidationResult(True, value, None, f"evaluates to {value}")
