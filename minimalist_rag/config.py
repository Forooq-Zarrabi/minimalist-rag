"""Runtime settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Cosine similarity below which a substantive student message is treated as
# unrelated to the sources. The scale differs by embedder, so each has its own.
DEFAULT_MIN_RELEVANCE = {"openai": 0.25, "hashing": 0.10}


@dataclass
class Settings:
    chat_model: str = os.getenv("MINIMALIST_CHAT_MODEL", "gpt-5.1")
    embed_model: str = os.getenv("MINIMALIST_EMBED_MODEL", "text-embedding-3-small")
    # "openai" uses OpenAI embeddings; "hashing" runs fully offline (tests, demos).
    embedder: str = os.getenv("MINIMALIST_EMBEDDER", "openai")
    chunk_size: int = int(os.getenv("MINIMALIST_CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("MINIMALIST_CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("MINIMALIST_TOP_K", "4"))
    max_moves: int = 3  # Minimalist-S3 Move Rules: up to 3 moves per turn
    # Only sent to models that accept it (GPT-4 family); GPT-5 family models use their default.
    temperature: float | None = float(os.environ["MINIMALIST_TEMPERATURE"]) if os.getenv("MINIMALIST_TEMPERATURE") else None
    # A message needs at least this many content words before it can be flagged off-topic,
    # so short replies such as "ok, next" or "I'm not sure" are never redirected.
    off_topic_min_words: int = 6
    min_relevance: float | None = None

    def __post_init__(self) -> None:
        if self.min_relevance is None:
            env = os.getenv("MINIMALIST_MIN_RELEVANCE")
            self.min_relevance = float(env) if env else DEFAULT_MIN_RELEVANCE.get(self.embedder, 0.25)
