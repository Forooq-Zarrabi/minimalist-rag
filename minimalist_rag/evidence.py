"""Check whether a quote a student places on the concept map actually appears in a source.

Deterministic string matching, no LLM: the result must be trustworthy enough to show
the student, and an LLM judging its own retrieval could hallucinate a match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from rapidfuzz import fuzz

from .ingest import Document

Status = Literal["verbatim", "close", "not_found"]
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


@dataclass(frozen=True)
class EvidenceResult:
    status: Status
    source: str | None = None
    page: int | None = None
    matched_text: str | None = None
    similarity: float = 0.0  # 0-100

    @property
    def label(self) -> str:
        where = f"{self.source}, p. {self.page}" if self.source else ""
        return {
            "verbatim": f"Found word for word in {where}",
            "close": f"Close match in {where}: check the exact wording",
            "not_found": "Not found in your sources: is this a paraphrase or from another source?",
        }[self.status]


def normalise(text: str) -> str:
    text = text.translate(_QUOTES).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_quote(quote: str, documents: dict[str, Document], source: str | None = None,
                close_threshold: float = 88.0) -> EvidenceResult:
    target = normalise(quote.strip().strip('"'))
    if len(target.split()) < 3:
        return EvidenceResult(status="not_found")
    names = [source] if source in documents else sorted(documents)

    best = EvidenceResult(status="not_found")
    for name in names:
        for page_no, page_text in enumerate(documents[name].pages, start=1):
            page_norm = normalise(page_text)
            if target in page_norm:
                return EvidenceResult("verbatim", name, page_no, _excerpt(page_text, quote), 100.0)
            alignment = fuzz.partial_ratio_alignment(target, page_norm)
            if alignment and alignment.score > best.similarity:
                best = EvidenceResult(
                    "close" if alignment.score >= close_threshold else "not_found",
                    name, page_no, page_norm[alignment.dest_start:alignment.dest_end], alignment.score,
                )
    if best.status == "not_found":
        return EvidenceResult(status="not_found", similarity=best.similarity)
    return best


def _excerpt(page_text: str, quote: str) -> str:
    """Return the original-case text of a verbatim match (falls back to the quote)."""
    pattern = r"\W+".join(re.escape(w) for w in normalise(quote).split())
    match = re.search(pattern, page_text.translate(_QUOTES), flags=re.IGNORECASE)
    return match.group(0) if match else quote
