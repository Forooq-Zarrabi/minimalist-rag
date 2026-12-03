"""Retrieval for the tutor: relevant passages plus an on-topic signal for task anchoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .embeddings import content_words
from .store import Hit, SourceStore


@dataclass
class Retrieval:
    query: str
    hits: list[Hit] = field(default_factory=list)
    top_score: float = 0.0
    coverage: float = 1.0  # share of the message's content words found in the sources
    off_topic: bool = False  # forwarded to Adaptive Guidance's task-anchoring rule
    named_sources: list[str] = field(default_factory=list)  # sources the user referred to by name


class Retriever:
    def __init__(self, store: SourceStore, top_k: int = 4, min_relevance: float = 0.25,
                 off_topic_min_words: int = 6, min_coverage: float = 0.5) -> None:
        self.store = store
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.off_topic_min_words = off_topic_min_words
        self.min_coverage = min_coverage

    def named_sources(self, message: str) -> list[str]:
        """Sources the message names, e.g. "reading 1", "Reading_1" or "reading-1" for reading_1."""
        found = []
        for name in self.store.sources:
            words = re.split(r"[\s_-]+", name)
            pattern = r"\b" + r"[\s_-]*".join(re.escape(w) for w in words) + r"\b"
            if re.search(pattern, message, re.IGNORECASE):
                found.append(name)
        return found

    def retrieve(self, message: str, context: str = "") -> Retrieval:
        """Retrieve passages for a student message.

        ``context`` (e.g. the tutor's last question) is appended to the search query so
        short answers like "the second one" still find the passage under discussion.
        The off-topic flag is decided on the student's own words only, and needs two signals
        to agree: low semantic similarity AND low overlap with the sources' vocabulary. A wrong
        redirect interrupts a student who is on task, so the flag errs towards staying quiet.
        """
        query = f"{message}\n{context}".strip()
        named = self.named_sources(message)
        hits = self.store.query(query, k=self.top_k)
        if named:
            # Passages from the sources the user named come first, then the best of the rest.
            per_source = max(1, self.top_k // len(named))
            first = [h for name in named for h in self.store.query(message, k=per_source, source=name)]
            ids = {h.chunk.id for h in first}
            hits = (first + [h for h in hits if h.chunk.id not in ids])[: self.top_k]
        own_hits = self.store.query(message, k=1) if context else hits[:1]
        top_own = own_hits[0].score if own_hits else 0.0
        coverage = self.store.vocabulary_coverage(message)
        substantive = len(content_words(message)) >= self.off_topic_min_words
        off_topic = (bool(self.store.sources) and substantive
                     and top_own < self.min_relevance and coverage < self.min_coverage)
        return Retrieval(query=query, hits=hits, top_score=top_own, coverage=coverage, off_topic=off_topic,
                         named_sources=named)
