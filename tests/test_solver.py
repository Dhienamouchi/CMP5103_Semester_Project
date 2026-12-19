from fractions import Fraction

from tot_game24.game24.solver import is_solvable, solution_count, solutions
from tot_game24.game24.validator import validate_expression


def test_known_solvable():
    assert is_solvable([4, 9, 10, 13])
    assert is_solvable([1, 2, 3, 4])


def test_known_unsolvable():
    assert not is_solvable([1, 1, 1, 1])
    assert not is_solvable([1, 1, 1, 2])
    assert solution_count([1, 1, 1, 1]) == 0


def test_exact_fractions_needed():
    # 8 / (3 - 8/3) = 24 needs exact rational arithmetic
    assert is_solvable([3, 3, 8, 8])
    assert is_solvable([1, 5, 5, 5])  # 5 * (5 - 1/5)


def test_division_by_zero_never_crashes():
    assert solution_count([0, 0, 0, 0]) == 0
    assert not is_solvable([0, 0, 0, 25])
    assert is_solvable([0, 6, 4, 1]) == (solution_count([0, 6, 4, 1]) > 0)  # runs without raising


def test_every_solution_uses_all_numbers_and_validates():
    for nums in ([4, 9, 10, 13], [3, 3, 8, 8], [1, 5, 5, 5], [2, 2, 2, 3]):
        sols = solutions(nums)
        for s in sols:
            r = validate_expression(s, nums)
            assert r.valid and r.value == Fraction(24), (nums, s)


def test_commutative_variants_counted_once():
    sols = solutions([1, 2, 3, 4])
    assert len(sols) == len(set(sols))


def test_unsolvable_with_target_change():
    assert solution_count([1, 1, 1, 1], target=1) > 0
