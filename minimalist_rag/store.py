"""Vector store for source chunks (ChromaDB), plus full page text for evidence checks."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import chromadb

from .embeddings import Embedder, content_words, stem
from .ingest import Chunk, Document, chunk_document


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is closer


class _ChromaAdapter(chromadb.EmbeddingFunction):
    """Lets Chroma call our embedder, so the same embedder is used for documents and queries."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        return list(self._embedder.embed(list(input)))

    @staticmethod
    def name() -> str:
        return "minimalist-adapter"

    def get_config(self) -> dict:
        return {}


class SourceStore:
    def __init__(self, embedder: Embedder, persist_dir: str | None = None, collection: str | None = None) -> None:
        settings = chromadb.Settings(anonymized_telemetry=False)
        client = (
            chromadb.PersistentClient(path=persist_dir, settings=settings)
            if persist_dir
            else chromadb.EphemeralClient(settings=settings)
        )
        # A unique default name keeps concurrent app sessions from sharing one collection.
        self._collection = client.get_or_create_collection(
            name=collection or f"sources-{uuid.uuid4().hex[:12]}",
            embedding_function=_ChromaAdapter(embedder),
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = embedder
        self.documents: dict[str, Document] = {}
        self._chunks: dict[str, Chunk] = {}
        self._vocab: dict[str, set[str]] = {}  # per source, stemmed content words

    # --- writing -------------------------------------------------------------
    def add_document(self, doc: Document, chunk_size: int = 600, overlap: int = 120) -> int:
        if doc.name in self.documents:
            self.remove_document(doc.name)
        chunks = chunk_document(doc, chunk_size, overlap)
        self._collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )
        self.documents[doc.name] = doc
        self._chunks.update({c.id: c for c in chunks})
        self._vocab[doc.name] = {stem(w) for page in doc.pages for w in content_words(page)}
        return len(chunks)

    def remove_document(self, name: str) -> None:
        self._collection.delete(where={"source": name})
        self.documents.pop(name, None)
        self._vocab.pop(name, None)
        self._chunks = {k: c for k, c in self._chunks.items() if c.source != name}

    # --- reading -------------------------------------------------------------
    @property
    def sources(self) -> list[str]:
        return sorted(self.documents)

    def __len__(self) -> int:
        return len(self._chunks)

    def vocabulary_coverage(self, text: str) -> float:
        """Share of the text's content words that occur anywhere in the sources (0-1)."""
        words = [stem(w) for w in content_words(text)]
        if not words:
            return 1.0
        vocab = set().union(*self._vocab.values()) if self._vocab else set()
        return sum(w in vocab for w in words) / len(words)

    def query(self, text: str, k: int = 4, source: str | None = None) -> list[Hit]:
        if not self._chunks:
            return []
        result = self._collection.query(
            query_texts=[text],
            n_results=min(k, len(self._chunks)),
            where={"source": source} if source else None,
        )
        return [
            Hit(chunk=self._chunks[chunk_id], score=1.0 - float(distance))
            for chunk_id, distance in zip(result["ids"][0], result["distances"][0])
        ]
