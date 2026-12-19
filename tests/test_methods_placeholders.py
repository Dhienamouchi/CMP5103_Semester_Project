import pytest

from tot_game24.game24.puzzles import Puzzle
from tot_game24.methods.cot_sc import CoTSCMethod


@pytest.mark.parametrize("cls", [CoTSCMethod])
def test_methods_are_unimplemented(cls):
    with pytest.raises(NotImplementedError):
        cls().solve(Puzzle("puzzle_0001", (1, 2, 3, 4)), None, None)
