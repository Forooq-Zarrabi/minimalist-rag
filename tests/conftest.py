import warnings

import pytest

from minimalist_rag.config import Settings
from minimalist_rag.engine import build_session, load_samples

warnings.filterwarnings("ignore", category=DeprecationWarning)


class RecordingLLM:
    """Returns a scripted reply and records what the tutor sent."""

    def __init__(self, reply: str = "[FOLLOW-UP] Why did you choose that idea?") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, system: str, messages: list[dict]) -> str:
        self.calls.append((system, messages))
        return self.reply


@pytest.fixture
def offline_settings():
    return Settings(embedder="hashing", min_relevance=0.10)


@pytest.fixture
def session(offline_settings, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = build_session(offline_settings, llm=RecordingLLM())
    load_samples(s)
    return s
