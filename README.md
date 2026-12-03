# Minimalist-RAG

A dialogic research synthesis assistant that uses retrieval-augmented generation (RAG) to ask
better questions instead of handing out answers.

A researcher loads their own sources (PDF, TXT or MD). The assistant guides them through the ten
task steps of conceptual transformation, from reviewing sources to formulating one super-theme,
while they build a concept map beside the chat. It never writes the synthesis for them.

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
    subgraph SP[System prompt: Minimalist-S3 modules + RAG additions]
      DA[Discourse Architecture + Move Rules]
      AG[Adaptive Guidance]
      TS[Task Steps]
      SG[Source Grounding]
    end
    SP --> L[LLM - GPT-5.1]
    S --> L
    L -->|annotated moves| P[Move parser<br/>Move Rules, step control]
    P --> C[Checks: leakage, compliance]
    C --> O[Reply + session log]
    Q[Quote added to map] --> E[Evidence checker<br/>exact + fuzzy match] --> M
```

**The study prompts, verbatim.** [`prompts/minimalist/`](minimalist_rag/prompts/minimalist) and
[`prompts/baseline/`](minimalist_rag/prompts/baseline) hold the Minimalist-S3 and Baseline-S3 system
prompts from Study 3, split into their Functional Prompt Engineering modules:

| Module | Minimalist | Baseline |
| --- | --- | --- |
| Key Constraints, Role, Context | ✓ | ✓ (without the move limit and probing rule) |
| Discourse Architecture + Move Rules | ✓ | — |
| Adaptive Guidance | ✓ | ✓ identical |
| Task Steps | ✓ | ✓ identical |
| Expected Output | ✓ annotated moves | ✓ |

**What this app adds** ([`prompts/rag_additions/`](minimalist_rag/prompts/rag_additions), identical in
both conditions, appended after the study prompt):
- **Source Grounding:** how to use the retrieved passages.
- **Step Tracking:** a hidden `[NEXT-STEP: n]` line so the app can follow the task step.
- For Minimalist only, one line fixing how its existing move annotations are written (`[F-A] …`) so the
  app can read them. The baseline is not annotated and its replies are shown as written.

The app parses Minimalist's annotations (PE, I, F-I, F-A, F-In, F-E, F-Ex, F-SR, EE, DE), checks them
against the Move Rules, hides them from the user and logs them, so every session is already coded by
move type.

**Model.** Defaults to `gpt-5.1`; set `MINIMALIST_CHAT_MODEL=gpt-4o` to match the model used in the
thesis studies.

## Quick start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...      # optional: without it the app runs in offline demo mode
streamlit run app.py
```

Click **Load sample sources** for the seven readings on cognitive friction used in Study 3, or upload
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
| Offline hashing | 0.88 | 1.00 | 0.94 |
| OpenAI `text-embedding-3-small` | _run with key_ | | |

**Dialogic compliance:** four scripted students (on task, answer-seeking, off-topic and jumping
ahead, unsupported claim) replayed against both conditions. Every turn is checked against rules both
study prompts share: ends with an open question, non-evaluative acknowledgement, no copying from
sources. Minimalist turns are also checked for correct annotation, the Move Rules (at most 3 moves,
Initiating Move alone, one Follow-up per response) and whether they contain a Follow-up Move. Mean words
per turn is reported for both. Transcripts and per-turn results are saved to `eval/results/`.

## Engineering

- **Tests:** 59 pytest tests covering ingestion, retrieval, off-topic detection, evidence matching, move parsing and Move Rules, compliance metrics, prompt composition and the model client. They run offline with no API calls.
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
  prompts/minimalist/      Minimalist-S3 prompt modules (verbatim)
  prompts/baseline/        Baseline-S3 prompt modules (verbatim)
  prompts/rag_additions/   modules added for retrieval and step tracking
  tutor.py                 prompt composition, turn handling, logging
  moves.py                 move parsing, limit, leakage detection
  metrics.py               evaluation metrics
  engine.py                wiring
eval/                      retrieval and dialogue evaluations
tests/                     unit tests
```

## Limitations

- The model, the retrieved passages and the two added modules differ from Study 3, so results are not directly comparable with the thesis.
- The off-topic and leakage checks are heuristics. Thresholds are tuned on the sample sources and should be re-checked on a new corpus.
- Scanned PDFs need OCR before upload.
- The evaluation scripts measure adherence to the design, not learning outcomes. Those need a study like the thesis's.

## Next

Each prompt module is a separate file with a single function, which makes it the seam for a
multi-agent version (thesis §8.4, Direction 2).

---
Foroogh Baradaran Zarrabi · School of Computer Science, University of Technology Sydney
