"""Retrieval evaluation: does the right source page come back for each labelled question?

    python eval/run_retrieval.py                     # offline hashing embedder
    python eval/run_retrieval.py --embedder openai   # needs OPENAI_API_KEY
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minimalist_rag.config import DEFAULT_MIN_RELEVANCE, Settings
from minimalist_rag.engine import build_session, load_samples
from minimalist_rag.metrics import reciprocal_rank

QUESTIONS = Path(__file__).with_name("retrieval_questions.jsonl")


def evaluate(embedder: str, k: int = 4) -> dict:
    settings = Settings(embedder=embedder, top_k=k, min_relevance=DEFAULT_MIN_RELEVANCE[embedder])
    session = build_session(settings, api_key=None if embedder == "hashing" else "")
    if session.tutor.settings.embedder != embedder:
        raise SystemExit(f"Embedder {embedder!r} needs OPENAI_API_KEY to be set")
    load_samples(session)

    rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    hits1 = hitsk = mrr = 0.0
    misses = []
    for row in rows:
        ranked = [(h.chunk.source, h.chunk.page) for h in session.store.query(row["question"], k=k)]
        rr = reciprocal_rank(ranked, (row["source"], row["page"]))
        hits1 += rr == 1.0
        hitsk += rr > 0
        mrr += rr
        if rr < 1.0:
            misses.append({"question": row["question"], "expected": [row["source"], row["page"]], "got": ranked[:2]})
    n = len(rows)
    return {"embedder": embedder, "questions": n, "k": k, "hit@1": round(hits1 / n, 3),
            f"hit@{k}": round(hitsk / n, 3), "mrr": round(mrr / n, 3), "misses": misses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default="hashing", choices=["hashing", "openai"])
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--min-hit-at-k", type=float, default=0.0, help="Fail (exit 1) below this score; used in CI")
    args = parser.parse_args()
    result = evaluate(args.embedder, args.k)
    print(json.dumps(result, indent=2))
    if result[f"hit@{args.k}"] < args.min_hit_at_k:
        sys.exit(1)
