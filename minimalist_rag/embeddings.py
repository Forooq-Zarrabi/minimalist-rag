"""Text embedders: OpenAI for real use, a hashing embedder for offline tests and demos."""

from __future__ import annotations

import hashlib
import re
from itertools import pairwise
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z][a-z'-]+")
STOPWORDS = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves", "also", "may", "many", "much", "often", "one", "rather", "than", "via"]
)


def content_words(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 2]


def stem(word: str) -> str:
    """Crude suffix stripping, enough to match "assessment"/"assess" style variants."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ers", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:  # shape (n, dim), rows L2-normalised
        ...


class HashingEmbedder:
    """Deterministic bag-of-words + bigram hashing embedder. No network, no model download.

    Retrieval quality is far below a neural embedder, but it is good enough to test the
    pipeline end to end and to run the app without an API key.
    """

    name = "hashing"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = [stem(w) for w in content_words(text)]
        return words + [f"{a}_{b}" for a, b in pairwise(words)]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                digest = hashlib.md5(feature.encode()).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                out[row, index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, client, model: str = "text-embedding-3-small", batch_size: int = 128) -> None:
        self.client = client
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        out = np.asarray(vectors, dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def make_embedder(kind: str, client=None, model: str = "text-embedding-3-small") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "openai":
        if client is None:
            raise ValueError("The OpenAI embedder needs an OpenAI client (set OPENAI_API_KEY)")
        return OpenAIEmbedder(client, model)
    raise ValueError(f"Unknown embedder {kind!r}; use 'openai' or 'hashing'")
