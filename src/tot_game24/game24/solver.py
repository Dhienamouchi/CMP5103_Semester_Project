"""Exact exhaustive Game of 24 solver (ground truth; never shown to an LLM).

Expressions are enumerated with `fractions.Fraction`, so there is no
floating-point error. Division by zero branches are skipped.

Solution count (the difficulty measure): the number of *distinct* expression
strings that use all inputs exactly once and evaluate to the target, where the
operands of the commutative operators + and * are put in sorted order. So
`(a + b)` and `(b + a)` count once, but `(a + b) + c` and `a + (b + c)` count
twice (associativity and algebraic identities are not collapsed).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Sequence

_Item = tuple[Fraction, str]


def _combine(a: _Item, b: _Item) -> list[_Item]:
    (x, sx), (y, sy) = a, b
    lo, hi = sorted((sx, sy))
    out = [(x + y, f"({lo} + {hi})"), (x * y, f"({lo} * {hi})"),
           (x - y, f"({sx} - {sy})"), (y - x, f"({sy} - {sx})")]
    if y != 0:
        out.append((x / y, f"({sx} / {sy})"))
    if x != 0:
        out.append((y / x, f"({sy} / {sx})"))
    return out


def _search(items: list[_Item], target: Fraction, found: set[str]) -> None:
    if len(items) == 1:
        if items[0][0] == target:
            found.add(items[0][1])
        return
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            rest = [it for k, it in enumerate(items) if k not in (i, j)]
            for merged in _combine(items[i], items[j]):
                _search(rest + [merged], target, found)


def solutions(numbers: Sequence[int], target: int = 24) -> list[str]:
    """All distinct solution expressions, sorted. Outer parentheses are removed."""
    found: set[str] = set()
    _search([(Fraction(n), str(n)) for n in numbers], Fraction(target), found)
    return sorted(s[1:-1] if s.startswith("(") else s for s in found)


def is_solvable(numbers: Sequence[int], target: int = 24) -> bool:
    return bool(solutions(numbers, target))


def solution_count(numbers: Sequence[int], target: int = 24) -> int:
    return len(solutions(numbers, target))
