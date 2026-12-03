"""Evaluation metrics for retrieval and for the tutor's adherence to its design.

Checks that apply to both conditions come from rules shared by both study prompts
(open-ended questions, non-evaluative acknowledgement, guiding rather than providing
information). Annotation and Move Rule checks apply to Minimalist only, since only its
prompt defines them; for the baseline they are None.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .moves import FOLLOW_UP_TAGS, ParsedTurn, move_rule_violations

# Evaluative praise of the answer itself, which the non-evaluative acknowledgement rule forbids.
_EVALUATIVE = re.compile(
    r"\b(great|excellent|perfect|brilliant|fantastic|good) (idea|point|answer|choice|insight|job|work)\b"
    r"|\b(that'?s|you'?re|exactly) (right|correct)\b|\bwell done\b|\bspot on\b",
    re.IGNORECASE,
)
_YES_NO_START = re.compile(r"^(is|are|was|were|do|does|did|can|could|will|would|have|has|should|shall)\b", re.IGNORECASE)
_WH_WORD = re.compile(r"\b(what|which|why|how|where|when|who|whom|whose|in what way)\b", re.IGNORECASE)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def reciprocal_rank(ranked: list[tuple[str, int]], expected: tuple[str, int]) -> float:
    for rank, item in enumerate(ranked, start=1):
        if item == expected:
            return 1.0 / rank
    return 0.0


def last_question(text: str) -> str | None:
    """The final question of a turn (after any lead-in such as "Look at page 2:"), or None."""
    stripped = _EMOJI.sub("", text).strip()
    if not stripped.endswith("?"):
        return None
    sentence = re.split(r"(?<=[.!?])\s+", stripped)[-1]
    return re.split(r"[:;]\s+", sentence)[-1]


def is_open_question(question: str) -> bool:
    """Open = asks what/which/why/how...; closed = a yes/no question ("Is that the main idea?")."""
    return bool(_WH_WORD.search(question)) or not _YES_NO_START.match(question)


@dataclass(frozen=True)
class TurnCompliance:
    ends_with_question: bool
    open_question: bool          # the closing question is not a yes/no question
    non_evaluative: bool
    no_source_leakage: bool
    annotated_correctly: bool | None   # Minimalist only
    follows_move_rules: bool | None    # Minimalist only

    @property
    def all_pass(self) -> bool:
        return all(v for v in vars(self).values() if v is not None)


def turn_compliance(parsed: ParsedTurn, leaks: list[str]) -> TurnCompliance:
    question = last_question(parsed.text)
    return TurnCompliance(
        ends_with_question=question is not None,
        open_question=question is not None and is_open_question(question),
        non_evaluative=not _EVALUATIVE.search(parsed.text),
        no_source_leakage=not leaks,
        annotated_correctly=(bool(parsed.moves) and all(m.tag != "UNTAGGED" for m in parsed.moves))
        if parsed.annotated else None,
        follows_move_rules=not move_rule_violations(parsed) if parsed.annotated else None,
    )


def has_follow_up(parsed: ParsedTurn) -> bool | None:
    return any(m.tag in FOLLOW_UP_TAGS for m in parsed.moves) if parsed.annotated else None
