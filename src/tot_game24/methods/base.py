"""Interface every reasoning method will implement. No algorithm lives here."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from tot_game24.api.client import LLMClient
from tot_game24.api.schemas import CallContext
from tot_game24.game24.puzzles import Puzzle


@dataclass
class MethodResult:
    answer: str | None                       # final expression proposed, if any
    trace: dict[str, Any] = field(default_factory=dict)  # raw model outputs / search record


class Method(ABC):
    name: str

    @abstractmethod
    def solve(self, puzzle: Puzzle, client: LLMClient, ctx: CallContext) -> MethodResult:
        """Receives only the puzzle (id, numbers, target); never solver output."""
