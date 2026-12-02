"""Load source documents and split them into page-aware chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int  # 1-based
    text: str


@dataclass(frozen=True)
class Document:
    name: str
    pages: list[str]  # page texts, index 0 = page 1


def clean_text(text: str) -> str:
    text = text.replace("­", "")            # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)      # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def load_document(path: str | Path, name: str | None = None) -> Document:
    """Read a PDF, .txt or .md file. In text files a form feed (\\f) marks a page break."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type {suffix!r}; use one of {sorted(SUPPORTED_SUFFIXES)}")
    if suffix == ".pdf":
        raw_pages = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
    else:
        raw_pages = path.read_text(encoding="utf-8").split("\f")
    pages = [clean_text(p) for p in raw_pages]
    if not any(pages):
        raise ValueError(f"No extractable text in {path.name} (a scanned PDF needs OCR first)")
    return Document(name=name or path.stem, pages=pages)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text) if s]


def chunk_document(doc: Document, size: int = 600, overlap: int = 120) -> list[Chunk]:
    """Greedy sentence packing per page; chunks never cross pages so citations stay exact.

    Each new chunk starts with the trailing sentences of the previous one (up to
    ``overlap`` characters) so an idea split across a boundary is still retrievable.
    """
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(doc.pages, start=1):
        current: list[str] = []
        for sentence in split_sentences(page_text):
            if current and len(" ".join(current + [sentence])) > size:
                chunks.append(_make_chunk(doc.name, page_no, current, len(chunks)))
                carry: list[str] = []
                for prev in reversed(current):
                    if len(" ".join([prev] + carry)) > overlap:
                        break
                    carry.insert(0, prev)
                current = carry
            current.append(sentence)
        if current:
            chunks.append(_make_chunk(doc.name, page_no, current, len(chunks)))
    return chunks


def _make_chunk(source: str, page: int, sentences: list[str], index: int) -> Chunk:
    return Chunk(id=f"{source}::p{page}::c{index}", source=source, page=page, text=" ".join(sentences))
