# Minimalist-RAG

A dialogic research synthesis assistant that uses retrieval-augmented generation (RAG) to ask
better questions instead of handing out answers.

A researcher loads their own sources (PDF, TXT or MD). The assistant guides them through selecting
main ideas, organising them into macro themes and constructing a super proposition, while they
build a concept map beside the chat. It never writes the synthesis for them.

It extends **Minimalist**, the dialogic AI assistant from my PhD thesis, *Augmenting Discourse
Synthesis through Scaffolding with Dialogic AI Assistants* (UTS, 2026). In a randomised controlled
study, Minimalist's follow-up structure alone improved how well students connected, organised and
drew conclusions across sources, with the model, task steps and interface held constant.

## What RAG adds to a dialogic tutor

Most RAG systems retrieve passages so the model can answer. Here, retrieval serves the dialogue:

| Use of retrieval | What the researcher sees |
| --- | --- |
| **Grounded follow-up questions** | "Have another look at page 2 of Source B: how does it relate to the idea you just added?" |
| **Evidence checking** | Each quote placed on the concept map is matched against the sources: ✅ word for word (with page), 🟡 close match, ❌ not found |
| **Task anchoring** | A message unrelated to the sources is flagged, and the assistant redirects the researcher to the current step |
| **Leakage guard** | Every reply is checked for long spans copied from the sources, which would mean the assistant is selecting ideas on the researcher's behalf |

## How it works

```mermaid
flowchart LR
    U[Researcher message] --> R[Retriever<br/>ChromaDB + embeddings]
    R -->|passages + off-topic flag| S[STATE block]
    M[Concept map] --> S
    subgraph SP[System prompt: Functional Prompt Engineering modules]
      TS[Task Steps]
      DA[Discourse Architecture]
      AG[Adaptive Guidance]
      SG[Source Grounding]
    end
    SP --> L[LLM - GPT-4o]
    S --> L
    L -->|tagged moves| P[Move parser<br/>max 3 moves, step control]
    P --> C[Checks: leakage, compliance]
    C --> O[Reply + session log]
    Q[Quote added to map] --> E[Evidence checker<br/>exact + fuzzy match] --> M
```

**Functional Prompt Engineering.** The system prompt is split into modules with distinct functions,
one file each in [`minimalist_rag/prompts/`](minimalist_rag/prompts):

- **Task Steps:** what must be done (the 10 conceptual-transforming steps).
- **Discourse Architecture:** how the interaction unfolds (IRF exchanges, open-ended follow-ups mapped to critical thinking skills).
- **Adaptive Guidance:** keeping support personalised (non-evaluative acknowledgement, task anchoring).
- **Source Grounding:** new in this version; the rules for using retrieved passages.

The model writes each turn as tagged discourse moves (`[FOLLOW-UP]`, `[INITIATING]`...). The app
parses them, enforces the three-move limit, strips the tags for display and logs them, so every
session is already coded by move type for analysis.

**Two conditions.** `baseline` removes the Discourse Architecture module and keeps everything else,
reproducing the controlled contrast from the thesis studies.

## Quick start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...      # optional: without it the app runs in offline demo mode
streamlit run app.py
```

Click **Load sample sources** for three short readings on generative AI and assessment, or upload
your own papers.

**Docker**

```bash
docker build -t minimalist-rag .
docker run -e OPENAI_API_KEY=sk-... -p 8501:8501 minimalist-rag
```

**Offline mode.** With no key, embeddings use a local hashing embedder and replies come from a
template. This is for demonstrating the interface and running tests, not for tutoring.

## Evaluation

```bash
python eval/run_retrieval.py                     # retrieval accuracy (add --embedder openai)
python eval/run_dialogue.py                      # dialogic compliance, both conditions (needs a key)
```

**Retrieval:** 16 labelled questions, each with the source page that answers it.

| Embedder | hit@1 | hit@4 | MRR |
| --- | --- | --- | --- |
| Offline hashing | 0.94 | 0.94 | 0.94 |
| OpenAI `text-embedding-3-small` | _run with key_ | | |

**Dialogic compliance:** four scripted students (on task, answer-seeking, off-topic and jumping
ahead, unsupported claim) replayed against both conditions. Each tutor turn is checked for: at most
3 moves, ends with an open question, non-evaluative acknowledgement, no copying from sources and
correct move tagging. The follow-up rate is reported per condition. Transcripts and per-turn
results are saved to `eval/results/`.

## Engineering

- **Tests:** 36 pytest tests covering ingestion, retrieval, off-topic detection, evidence matching, move parsing, compliance metrics and prompt composition. They run offline with no API calls.
- **CI:** GitHub Actions runs lint, tests, the retrieval evaluation (fails below 85% hit@4), a dialogue smoke test and a Docker build.
- **Research logging:** each session downloads as JSON, including every turn's moves, step, retrieved passages and relevance scores, off-topic flags, leakage and latency.
- **Privacy:** sources are held in memory for the session only; nothing is written to disk unless you set a persist directory. Only text sent to the chat and embedding APIs leaves the machine.

## Project structure

```
app.py                     Streamlit interface
minimalist_rag/
  ingest.py                PDF/TXT/MD loading, page-aware chunking
  embeddings.py            OpenAI and offline hashing embedders
  store.py                 ChromaDB vector store
  retriever.py             passage retrieval + off-topic signal
  evidence.py              quote verification
  prompts/                 Functional Prompt Engineering modules
  tutor.py                 prompt composition, turn handling, logging
  moves.py                 move parsing, limit, leakage detection
  metrics.py               evaluation metrics
  engine.py                wiring
eval/                      retrieval and dialogue evaluations
tests/                     unit tests
```

## Using your own prompts

Replace the module files in `minimalist_rag/prompts/` (for example with the full Minimalist-S3
prompts from the project's OSF repository). Keep the output-format module so moves stay parseable.

## Limitations

- Prompt modules are reconstructed from the design described in the thesis, not the exact study prompts.
- The off-topic and leakage checks are heuristics. Thresholds are tuned on the sample sources and should be re-checked on a new corpus.
- Scanned PDFs need OCR before upload.
- The evaluation scripts measure adherence to the design, not learning outcomes. Those need a study like the thesis's.

## Next

Each prompt module is a separate file with a single function, which makes it the seam for a
multi-agent version (thesis §8.4, Direction 2).

---
Foroogh Baradaran Zarrabi · School of Computer Science, University of Technology Sydney
