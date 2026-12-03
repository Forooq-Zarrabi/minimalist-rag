import numpy as np
import pytest

from minimalist_rag.embeddings import HashingEmbedder, make_embedder


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder()
    a, b = emb.embed(["process based assessment"]), emb.embed(["process based assessment"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)


def test_similar_texts_score_higher_than_unrelated():
    emb = HashingEmbedder()
    q, near, far = emb.embed(["students rely on AI summaries", "students relying on AI summary", "chocolate cake recipe"])
    assert q @ near > q @ far


def test_openai_embedder_requires_client():
    with pytest.raises(ValueError):
        make_embedder("openai", client=None)


def test_store_returns_expected_source(session):
    hits = session.store.query("medical student reading X-rays to find subtle fractures", k=3)
    assert (hits[0].chunk.source, hits[0].chunk.page) == ("reading_6", 1)


def test_store_can_filter_by_source(session):
    hits = session.store.query("creativity", k=5, source="reading_3")
    assert hits and all(h.chunk.source == "reading_3" for h in hits)


def test_reloading_a_document_replaces_its_chunks(session):
    before = len(session.store)
    doc = session.store.documents["reading_1"]
    session.store.add_document(doc)
    assert len(session.store) == before


@pytest.mark.parametrize("message", [
    "My favourite football team won on the weekend and I watched the whole match with friends",
    "I need to book flights to Melbourne for the conference next month",
])
def test_unrelated_messages_are_flagged_off_topic(session, message):
    assert session.retriever.retrieve(message).off_topic


@pytest.mark.parametrize("message", [
    "I think reading 1 says difficulty makes people more creative because it slows automatic thinking",
    "Reading 3 argues that flow is better for creativity than struggle",
    "ok, next",                      # short replies are never redirected
    "I'm not sure",
])
def test_on_task_messages_are_not_flagged(session, message):
    assert not session.retriever.retrieve(message).off_topic


def test_nothing_is_off_topic_before_sources_are_loaded(offline_settings, monkeypatch):
    from minimalist_rag.engine import build_session
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    empty = build_session(offline_settings)
    retrieval = empty.retriever.retrieve("My favourite football team won the whole match on the weekend")
    assert retrieval.hits == [] and not retrieval.off_topic
