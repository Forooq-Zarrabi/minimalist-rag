"""Parse the tutor's annotated discourse moves, enforce the move limit and detect source leakage.

Move abbreviations follow the Minimalist-S3 prompt: PE (Preparatory Exchange), I (Initiating),
F-I / F-A / F-In / F-E / F-Ex / F-SR (the six Follow-up types), EE (Embedded Exchange) and
DE (Dependent Exchange). The baseline condition is not annotated, so its turn is kept whole.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .evidence import normalise

MOVE_TAGS = ("PE", "I", "F-I", "F-A", "F-IN", "F-E", "F-EX", "F-SR", "F", "EE", "DE")
FOLLOW_UP_TAGS = frozenset({"F-I", "F-A", "F-IN", "F-E", "F-EX", "F-SR", "F"})
# Tolerant of the common variants a model produces: [F-A], **[F-A]**, (F-A), F-A:
_TAG_ALT = "|".join(re.escape(t) for t in sorted(MOVE_TAGS, key=len, reverse=True))
_MOVE_LINE = re.compile(
    r"^\s*(?:\*\*)?\s*(?:\[(" + _TAG_ALT + r")\]|\((" + _TAG_ALT + r")\)|(" + _TAG_ALT + r")\s*:)\s*(?:\*\*)?\s*(.*)$",
    re.IGNORECASE,
)
_NEXT_STEP = re.compile(r"^\s*\[NEXT-STEP:\s*(\d+)\s*\]\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Move:
    tag: str  # one of MOVE_TAGS, "UNTAGGED" when an annotated turn ignored the format, "TURN" for baseline
    text: str

    @property
    def label(self) -> str:
        """Tag as written in the prompt (F-In, F-Ex), not upper-cased."""
        return {"F-IN": "F-In", "F-EX": "F-Ex"}.get(self.tag, self.tag)


@dataclass
class ParsedTurn:
    moves: list[Move] = field(default_factory=list)
    next_step: int | None = None
    truncated: bool = False  # True when the move limit was exceeded and moves were dropped
    annotated: bool = True

    @property
    def text(self) -> str:
        """What the user sees: the moves without annotations or control lines."""
        return "\n\n".join(m.text for m in self.moves if m.text)

    @property
    def raw(self) -> str:
        """Canonical form kept in the conversation history, so the model sees a consistent format."""
        lines = [f"[{m.label}] {m.text}" if self.annotated else m.text for m in self.moves]
        if self.next_step:
            lines.append(f"[NEXT-STEP: {self.next_step}]")
        return "\n".join(lines)


def parse_turn(raw: str, max_moves: int | None = 3, annotated: bool = True) -> ParsedTurn:
    next_step: int | None = None
    lines: list[str] = []
    for line in raw.splitlines():
        if step := _NEXT_STEP.match(line):
            next_step = int(step.group(1))
        else:
            lines.append(line)

    if not annotated:
        text = "\n".join(lines).strip()
        return ParsedTurn([Move("TURN", text)] if text else [], next_step, False, annotated=False)

    moves: list[Move] = []
    for line in lines:
        if not line.strip():
            continue
        if move := _MOVE_LINE.match(line):
            tag = next(g for g in move.groups()[:3] if g).upper()
            moves.append(Move(tag, move.group(4).strip()))
        elif moves:  # continuation of the previous move
            moves[-1] = Move(moves[-1].tag, f"{moves[-1].text}\n{line.strip()}")
        else:
            moves.append(Move("UNTAGGED", line.strip()))

    truncated = max_moves is not None and len(moves) > max_moves
    if truncated:
        # Keep the opening moves and the closing call to action, drop the middle.
        moves = moves[: max_moves - 1] + [moves[-1]]
    return ParsedTurn(moves=moves, next_step=next_step, truncated=truncated)


def move_rule_violations(parsed: ParsedTurn) -> list[str]:
    """Check a Minimalist turn against the Move Rules in the S3 prompt."""
    tags = [m.tag for m in parsed.moves]
    problems = []
    if parsed.truncated or len(tags) > 3:
        problems.append("more than 3 moves")
    if tags.count("I") > 1:
        problems.append("more than one Initiating Move")
    if "I" in tags and len(tags) > 1:
        problems.append("Initiating Move not alone in its turn")
    if tags[:1] == ["PE"] and len(tags) > 1:
        problems.append("Preparatory Exchange as Move 1 but other moves follow")
    if sum(t in FOLLOW_UP_TAGS for t in tags) > 1:
        problems.append("more than one Follow-up Move")
    return problems


def find_leakage(reply: str, passages: list[str], min_words: int = 12) -> list[str]:
    """Spans of at least ``min_words`` consecutive words copied from a passage into the reply.

    Copying long spans means the tutor is handing over source content the user
    should be selecting themselves.
    """
    reply_words = normalise(reply).split()
    leaks: list[str] = []
    for passage in passages:
        passage_text = f" {' '.join(normalise(passage).split())} "
        i = 0
        while i + min_words <= len(reply_words):
            if f" {' '.join(reply_words[i:i + min_words])} " in passage_text:
                end = i + min_words
                while end < len(reply_words) and f" {' '.join(reply_words[i:end + 1])} " in passage_text:
                    end += 1
                leaks.append(" ".join(reply_words[i:end]))
                i = end
            else:
                i += 1
    return leaks
