import pytest

from minimalist_rag.ingest import Document, chunk_document, clean_text, load_document


def test_text_file_pages_split_on_form_feed(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text("Page one text.\fPage two text.")
    doc = load_document(path)
    assert doc.name == "paper"
    assert doc.pages == ["Page one text.", "Page two text."]


def test_unsupported_and_empty_files_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        load_document(tmp_path / "notes.docx")
    empty = tmp_path / "empty.txt"
    empty.write_text("   \f  ")
    with pytest.raises(ValueError, match="No extractable text"):
        load_document(empty)


def test_clean_text_joins_hyphenated_words_and_whitespace():
    assert clean_text("learn-\ning   is\n\nfun") == "learning is fun"


def test_chunks_stay_on_their_page_and_respect_size():
    sentences = " ".join(f"Sentence number {i} talks about assessment." for i in range(40))
    doc = Document("src", [sentences, "A short second page."])
    chunks = chunk_document(doc, size=200, overlap=60)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text) <= 260 for c in chunks)  # size plus at most one sentence over
    assert len({c.id for c in chunks}) == len(chunks)


def test_consecutive_chunks_overlap():
    sentences = " ".join(f"Idea {i} is here." for i in range(30))
    chunks = chunk_document(Document("src", [sentences]), size=120, overlap=40)
    first_last_sentence = chunks[0].text.split(". ")[-1]
    assert first_last_sentence.rstrip(".") in chunks[1].text
