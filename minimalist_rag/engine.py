"""Wire the parts together: one call builds a store, retriever and tutor."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from .config import DEFAULT_MIN_RELEVANCE, Settings
from .embeddings import make_embedder
from .ingest import load_document
from .llm import ChatLLM, OfflineLLM, OpenAIChat
from .retriever import Retriever
from .store import SourceStore
from .tutor import Condition, DialogicTutor

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_sources"


@dataclass
class Session:
    store: SourceStore
    retriever: Retriever
    tutor: DialogicTutor
    online: bool  # True when a real chat model is connected


def build_session(settings: Settings | None = None, api_key: str | None = None,
                  condition: Condition = "minimalist", llm: ChatLLM | None = None) -> Session:
    """Without an API key the session falls back to offline hashing embeddings and the template LLM."""
    settings = settings or Settings()
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    client = None
    if api_key:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    elif settings.embedder == "openai":
        settings = replace(settings, embedder="hashing", min_relevance=DEFAULT_MIN_RELEVANCE["hashing"])

    embedder = make_embedder(settings.embedder, client, settings.embed_model)
    store = SourceStore(embedder)
    retriever = Retriever(store, settings.top_k, settings.min_relevance, settings.off_topic_min_words)
    if llm is None:
        llm = OpenAIChat(client, settings.chat_model, settings.temperature) if client else OfflineLLM()
    tutor = DialogicTutor(llm, retriever, settings, condition)
    return Session(store, retriever, tutor, online=client is not None)


def load_samples(session: Session, settings: Settings | None = None) -> list[str]:
    settings = settings or session.tutor.settings
    names = []
    for path in sorted(SAMPLE_DIR.glob("*.txt")):
        doc = load_document(path)
        session.store.add_document(doc, settings.chunk_size, settings.chunk_overlap)
        names.append(doc.name)
    return names
