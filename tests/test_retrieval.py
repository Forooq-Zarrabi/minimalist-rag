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


@pytest.mark.parametrize("message", ["I think reading 1 says difficulty makes people more creative",
                                     "In Reading_1 the main idea is about creativity"])
def test_named_reading_comes_first(session, message):
    retrieval = session.retriever.retrieve(message)
    assert retrieval.named_sources == ["reading_1"]
    assert retrieval.hits[0].chunk.source == "reading_1"


def test_several_named_readings_are_all_included(session):
    retrieval = session.retriever.retrieve("Reading 2 and reading 7 both say friction should change over time")
    assert retrieval.named_sources == ["reading_2", "reading_7"]
    assert {h.chunk.source for h in retrieval.hits[:4]} >= {"reading_2", "reading_7"}


def test_reading_10_is_not_mistaken_for_reading_1(session):
    assert session.retriever.retrieve("reading 10 is missing").named_sources == []
