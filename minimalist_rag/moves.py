"""Parse the tutor's tagged discourse moves, enforce the move limit and detect source leakage."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .evidence import normalise

MOVE_TAGS = ("ENCOURAGEMENT", "USER-AGENCY", "INITIATING", "FOLLOW-UP", "CLARIFICATION", "EXPLANATION")
_MOVE_LINE = re.compile(r"^\s*\[(" + "|".join(re.escape(t) for t in MOVE_TAGS) + r")\]\s*(.*)$", re.IGNORECASE)
_NEXT_STEP = re.compile(r"^\s*\[NEXT-STEP:\s*(\d+)\s*\]\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Move:
    tag: str  # one of MOVE_TAGS, or "UNTAGGED" when the model ignored the format
    text: str


@dataclass
class ParsedTurn:
    moves: list[Move] = field(default_factory=list)
    next_step: int | None = None
    truncated: bool = False  # True when the model exceeded the move limit and moves were dropped

    @property
    def text(self) -> str:
        """What the researcher sees: the moves without tags or control lines."""
        return "\n\n".join(m.text for m in self.moves if m.text)

    @property
    def tagged(self) -> str:
        """Canonical tagged form, kept in the conversation history so the model sees a consistent format."""
        lines = [f"[{m.tag}] {m.text}" for m in self.moves]
        if self.next_step:
            lines.append(f"[NEXT-STEP: {self.next_step}]")
        return "\n".join(lines)


def parse_turn(raw: str, max_moves: int = 3) -> ParsedTurn:
    moves: list[Move] = []
    next_step: int | None = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        if step := _NEXT_STEP.match(line):
            next_step = int(step.group(1))
            continue
        if move := _MOVE_LINE.match(line):
            moves.append(Move(move.group(1).upper(), move.group(2).strip()))
        elif moves:  # continuation of the previous move
            moves[-1] = Move(moves[-1].tag, f"{moves[-1].text} {line.strip()}")
        else:
            moves.append(Move("UNTAGGED", line.strip()))

    truncated = len(moves) > max_moves
    if truncated:
        # Keep the opening moves and the closing call to action, drop the middle.
        moves = moves[: max_moves - 1] + [moves[-1]]
    return ParsedTurn(moves=moves, next_step=next_step, truncated=truncated)


def find_leakage(reply: str, passages: list[str], min_words: int = 12) -> list[str]:
    """Spans of at least ``min_words`` consecutive words copied from a passage into the reply.

    Copying long spans means the tutor is handing over source content the researcher
    should be selecting themselves.
    """
    reply_words = normalise(reply).split()
    leaks: list[str] = []
    for passage in passages:
        passage_text = f" {' '.join(normalise(passage).split())} "
        i = 0
        while i + min_words <= len(reply_words):
            span = reply_words[i : i + min_words]
            if f" {' '.join(span)} " in passage_text:
                end = i + min_words
                while end < len(reply_words) and f" {' '.join(reply_words[i:end + 1])} " in passage_text:
                    end += 1
                leaks.append(" ".join(reply_words[i:end]))
                i = end
            else:
                i += 1
    return leaks
