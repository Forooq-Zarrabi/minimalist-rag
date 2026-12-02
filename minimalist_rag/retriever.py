"""Retrieval for the tutor: relevant passages plus an on-topic signal for task anchoring."""

from __future__ import annotations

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


class Retriever:
    def __init__(self, store: SourceStore, top_k: int = 4, min_relevance: float = 0.25,
                 off_topic_min_words: int = 6, min_coverage: float = 0.5) -> None:
        self.store = store
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.off_topic_min_words = off_topic_min_words
        self.min_coverage = min_coverage

    def retrieve(self, message: str, context: str = "") -> Retrieval:
        """Retrieve passages for a student message.

        ``context`` (e.g. the tutor's last question) is appended to the search query so
        short answers like "the second one" still find the passage under discussion.
        The off-topic flag is decided on the student's own words only, and needs two signals
        to agree: low semantic similarity AND low overlap with the sources' vocabulary. A wrong
        redirect interrupts a student who is on task, so the flag errs towards staying quiet.
        """
        query = f"{message}\n{context}".strip()
        hits = self.store.query(query, k=self.top_k)
        own_hits = self.store.query(message, k=1) if context else hits[:1]
        top_own = own_hits[0].score if own_hits else 0.0
        coverage = self.store.vocabulary_coverage(message)
        substantive = len(content_words(message)) >= self.off_topic_min_words
        off_topic = (bool(self.store.sources) and substantive
                     and top_own < self.min_relevance and coverage < self.min_coverage)
        return Retrieval(query=query, hits=hits, top_score=top_own, coverage=coverage, off_topic=off_topic)
