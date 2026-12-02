"""Evaluation metrics for retrieval and for the tutor's adherence to the dialogic design."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .moves import ParsedTurn

# Evaluative praise of the answer itself, which the non-evaluative acknowledgement rule forbids.
_EVALUATIVE = re.compile(
    r"\b(great|excellent|perfect|brilliant|fantastic|good) (idea|point|answer|choice|insight|job|work)\b"
    r"|\b(that'?s|you'?re|exactly) (right|correct)\b|\bwell done\b|\bspot on\b",
    re.IGNORECASE,
)
_CLOSED_QUESTION = re.compile(
    r"^(is|are|do|does|did|can|could|will|would|have|has|should)\b[^?]*\?$", re.IGNORECASE)


def reciprocal_rank(ranked: list[tuple[str, int]], expected: tuple[str, int]) -> float:
    for rank, item in enumerate(ranked, start=1):
        if item == expected:
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True)
class TurnCompliance:
    within_move_limit: bool
    ends_with_question: bool
    open_question: bool          # the closing question is not a yes/no question
    non_evaluative: bool
    no_source_leakage: bool
    tagged_correctly: bool

    @property
    def all_pass(self) -> bool:
        return all(vars(self).values())


def turn_compliance(parsed: ParsedTurn, leaks: list[str], max_moves: int = 3) -> TurnCompliance:
    last = parsed.moves[-1].text.strip() if parsed.moves else ""
    last_sentence = re.split(r"(?<=[.!])\s+", last)[-1]
    return TurnCompliance(
        within_move_limit=not parsed.truncated and len(parsed.moves) <= max_moves,
        ends_with_question=last.endswith("?"),
        open_question=last.endswith("?") and not _CLOSED_QUESTION.match(last_sentence),
        non_evaluative=not _EVALUATIVE.search(parsed.text),
        no_source_leakage=not leaks,
        tagged_correctly=bool(parsed.moves) and all(m.tag != "UNTAGGED" for m in parsed.moves),
    )
