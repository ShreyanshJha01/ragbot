<div align="center">

# RagBot

**Local-first RAG document Q&A — grounded answers, inline citations, and a transparent pipeline.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Chroma](https://img.shields.io/badge/Chroma-FF6B6B?logo=chroma&logoColor=white)](https://www.trychroma.com/)
[![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-6366F1)](https://openrouter.ai/)

Upload PDF, DOCX, TXT, or Markdown files and ask questions in plain language. Answers come **only from your uploaded sources**, with inline `[n]` citations and source snippets.

</div>

---

## Features

- **Grounded document Q&A** — answers are generated only from retrieved source passages, never general knowledge.
- **Inline citations** — every source chunk is numbered `[1]…[n]`; citations render as clickable chips linked to filename, page, and snippet cards.
- **Local retrieval stack** — Granite English R2 embeddings, persistent Chroma vector store, and a local cross-encoder reranker. Your documents and vectors stay on your machine.
- **Query expansion** — a descriptive rewrite and a step-back question improve recall before retrieval.
- **Guardrails** — deterministic input and output checks for prompt injection, PII, unsafe content, answer length, and citation validity, with one automatic regeneration attempt.
- **Live pipeline trace** — each stage streams to the browser over Server-Sent Events, showing rewrite/step-back output, retrieval counts, rerank results, and guardrail status.
- **Built-in evaluation** — a small DeepEval GEval suite judges grounded answers with a custom OpenRouter judge, prints result tables to the terminal, and saves a report for the Streamlit dashboard.
- **Multi-document search** — chunks from all uploaded sources share one vector collection and are ranked together.
- **Simple configuration** — models, chunking, retrieval limits, and limits are configured via `.env`.
- **Single-file frontend** — Jinja2 + Tailwind CDN + vanilla JS; no build step.

---

## How It Works

### Query workflow

```text
POST /api/chat {query}
  → InputGuard      length · prompt injection · PII · banned content
      └─ blocked → safe refusal (no LLM calls)
  → Rewrite         descriptive search query           (OpenRouter utility model)
  → Step-back       broader background question        (OpenRouter utility model)
  → Retrieve        runs each variant through vector search → merge + dedupe
  → Rerank          cross-encoder against ORIGINAL query → top 5
  → Generate        numbered context [1]…[n] → grounded answer (OpenRouter main model)
  → OutputGuard     length · PII · banned content/leakage · citation validity
      └─ fail → one regeneration attempt → else safe fallback
  → final SSE event with answer + citation map
```

Progress is streamed to the browser as **Server-Sent Events** (`stage` events per pipeline step, then one `final` or `error` event). The answer itself is not token-streamed because the output guardrail must validate the complete response before anything is shown.

### Ingestion workflow

```text
upload → validate extension + 25 MB limit → save to data/uploads/
       → load (pypdf / python-docx / plain text) → recursive split 500 tokens / 150 overlap
       → embed (Granite English R2, 768 dims) → store in Chroma with metadata (doc_id, filename, page, chunk_index)
       → documents.status = ready | failed
```

Ingestion runs synchronously inside the upload request for now (single-user local app). The `documents.status` column (`processing` / `ready` / `failed`) allows moving to a background worker later without changing the API.

### Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│                    Browser (app/templates/index.html)            │
│        upload sources · pipeline trace · chat · citations        │
└───────────────────────────────┬──────────────────────────────────┘
                                │ HTTP / SSE
┌───────────────────────────────▼──────────────────────────────────┐
│                        FastAPI (app/main.py)                     │
│   routes/pages.py · routes/sources.py · routes/chat.py           │
└───────────────┬───────────────────────────────┬──────────────────┘
                │                               │
      ┌─────────▼─────────┐           ┌─────────▼──────────────┐
      │  Ingestion pipeline│           │   Query pipeline       │
      │  loaders → splitter│           │  guards → transforms   │
      │  → embeddings      │           │  → retrieve → rerank   │
      │  → Chroma          │           │  → generate → guards   │
      └─────────┬──────────┘           └─────────┬──────────────┘
                │                               │
      ┌─────────▼─────────┐           ┌─────────▼──────────────┐
      │ data/chroma (vectors)          │  OpenRouter LLMs       │
      │ data/uploads (files)           │  (main + utility)      │
      │ data/app.db (SQLite metadata)  └────────────────────────┘
      └───────────────────┘
```

For a deep dive into every file and control flow, see [`PROJECT_EXPLANATION.md`](PROJECT_EXPLANATION.md).

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web / API | FastAPI, Uvicorn, Pydantic |
| Frontend | Jinja2, Tailwind CDN, vanilla JavaScript, SSE |
| Orchestration | LangChain Core |
| Embeddings | `ibm-granite/granite-embedding-english-r2` (768 dims, 8192-token context) |
| Vector store | Chroma (persistent local) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | OpenRouter (configurable main + utility models) |
| Metadata store | SQLite |
| Documents | pypdf, python-docx, UTF-8 text |
| Evaluation | DeepEval GEval, custom OpenRouter judge |

---

## Getting Started

### Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai/) API key (required for chat; uploads work without one)

### Installation

```bash
# 1. Clone and enter the project
git clone https://github.com/YOUR_USERNAME/ragbot.git
cd ragbot

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell

# 3. On Linux, install CPU-only PyTorch first to avoid huge CUDA downloads
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install dependencies
pip install -r requirements.txt
# Optional: install evaluation-only dependencies
# pip install -r evaluation/requirements.txt

# 5. Configure environment
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
```

### Run

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000**.

> The first upload / first chat downloads the embedding model (~300 MB) and reranker (~90 MB) from Hugging Face and caches them locally, so the first request is slower.

---

## Configuration

All settings live in `.env` (see `.env.example` for the full list).

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | — | Required for chat |
| `OPENROUTER_MAIN_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Answer generation |
| `OPENROUTER_UTILITY_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Rewrite / step-back |
| `EMBEDDING_MODEL` | `ibm-granite/granite-embedding-english-r2` | Local embedding model |
| `EMBEDDING_DEVICE` | `cpu` | Embedding device |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder |
| `CHUNK_SIZE_TOKENS` | `500` | Chunk size |
| `CHUNK_OVERLAP_TOKENS` | `150` | Chunk overlap |
| `RETRIEVE_TOP_K` | `20` | Candidates retrieved per query variant |
| `RERANK_TOP_K` | `5` | Final chunks passed to generation |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `MAX_QUERY_CHARS` | `2000` | Input query limit |
| `MAX_ANSWER_CHARS` | `8000` | Output answer limit |

Default supported file types: **PDF, DOCX, TXT, MD**.

> Changing chunking or the embedding model requires clearing `data/chroma/` and re-uploading documents, since existing vectors were built with the old settings.

> Free OpenRouter endpoints are rate-limited and availability rotates. You can swap model names in `.env` and restart; paid models require OpenRouter credits.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/sources` | List uploaded documents and status |
| `POST` | `/api/sources` | Upload a document (`multipart/form-data`, field `file`) |
| `DELETE` | `/api/sources/{document_id}` | Delete document, stored file, and vectors |
| `POST` | `/api/chat` | Ask a question; returns SSE stream (`stage`, `final`, `error`) |

### SSE event shape

```text
event: stage
data: {"stage":"retrieve","label":"Retrieving relevant chunks","status":"ok","message":"Found 4 candidate chunk(s)"}

event: final
data: {"answer":"...","citations":[{"index":1,"doc_id":"...","filename":"notes.pdf","page":2,"snippet":"..."}],"blocked":false}
```

---

## Guardrails

| Stage | Checks |
|---|---|
| **Input** | Length (1–2000 chars), prompt injection patterns, PII (email, phone, card with Luhn check, SSN/Aadhaar-like IDs), banned/unsafe request content |
| **Output** | Length (1–8000 chars), PII, banned content + system-prompt leakage patterns, citation validity (`[n]` must refer to an existing context chunk) |

- Input failure stops before any LLM call and returns a fixed safe refusal.
- Output failure triggers one regeneration attempt with the failure reason; a second failure returns a safe fallback.
- Checks are deterministic regex/heuristic checks — no LLM judge.

---

## Evaluation

A small DeepEval evaluation lives in `evaluation/`. It reads question/expected-answer pairs from `golden_dataset.txt`, asks the main OpenRouter model to answer each question using `source_text.txt` as context, and judges the answers with a custom OpenRouter judge. DeepEval's `evaluate()` runs all nine GEval metrics for a question together and prints the result tables to the terminal: faithfulness, groundedness, answer relevancy, answer correctness, contextual precision, contextual recall, contextual relevancy, toxicity, and bias. Each run also saves a JSON report to `evaluation/reports/latest.json`.

```bash
# Optional dependencies
pip install -r evaluation/requirements.txt

# Run all cases and metrics (also saves evaluation/reports/latest.json)
python -m evaluation.evaluator

# Open the dashboard for the latest saved report
streamlit run evaluation/dashboard.py
```

Judge defaults to `OPENROUTER_MAIN_MODEL`; set `EVAL_JUDGE_MODEL` to override it. Evaluation does not touch the app database or vector store.

---

## Project Structure

```text
app/
├── main.py                       # FastAPI app, lifespan, router wiring
├── config.py                     # pydantic-settings configuration
├── db.py                         # SQLite `documents` table helpers
├── routes/
│   ├── pages.py                  # GET /
│   ├── sources.py                # upload / list / delete sources
│   └── chat.py                   # POST /api/chat (SSE)
├── rag/
│   ├── core/
│   │   ├── embeddings.py         # Granite R2 embedder + tokenizer
│   │   ├── vectorstore.py        # Chroma persistent store
│   │   ├── reranker.py           # local CrossEncoder
│   │   └── llm_openrouter.py     # OpenRouter chat adapter
│   ├── ingestion/
│   │   ├── loaders.py            # pdf / docx / txt / md
│   │   ├── splitter.py           # token-aware recursive 500/150
│   │   └── pipeline.py           # load → split → embed → index
│   └── query/
│       ├── state.py              # QueryState / QueryVariant / Citation
│       ├── events.py             # SSE event builders
│       ├── prompts.py            # all prompts + canned messages
│       ├── pipeline.py           # orchestration (stream_query)
│       ├── retrieve.py           # multi-variant vector retrieval + dedupe
│       ├── rerank.py
│       ├── generate.py           # context, citations, grounded answer
│       ├── transforms/           # rewrite.py, stepback.py, base.py
│       └── guards/               # input/output guards + checks
└── templates/
    └── index.html                # single-file frontend
evaluation/
├── judge.py                      # custom OpenRouter DeepEval judge
├── metrics.py                    # all GEval metric definitions
├── evaluator.py                  # answers golden questions, calls evaluate(), saves report
├── dashboard.py                  # Streamlit dashboard for the latest report
├── golden_dataset.txt            # evaluation questions + expected answers
├── source_text.txt / sample_qa.txt
├── reports/                      # gitignored latest evaluation report
└── requirements.txt
data/                             # gitignored runtime data (app.db, uploads/, chroma/)
.deepeval/                        # gitignored DeepEval run cache
```

---

## Extending the Project

- **Add a guard check:** subclass `GuardCheck` in `app/rag/query/guards/checks/` and add it to `InputGuard` or `OutputGuard`.
- **Add a query transform:** subclass `QueryTransform` in `app/rag/query/transforms/`, add prompts in `prompts.py`, and wire it in `query/pipeline.py`.
- **Change models:** edit `.env` only (`EMBEDDING_MODEL`, `RERANKER_MODEL`, `OPENROUTER_MAIN_MODEL`, `OPENROUTER_UTILITY_MODEL`).
- **Swap vector store:** update `app/rag/core/vectorstore.py` (e.g., Postgres + pgvector).
- **Extend evaluation:** add cases to `evaluation/golden_dataset.txt` or add GEval metric specs in `evaluation/metrics.py`.


---

## Why RagBot?

Compared with hosted notebook-style RAG tools, RagBot is:

- **Local-first** — source files, chunks, vectors, and SQLite metadata stay on your machine; only retrieved passages and queries go to the LLM.
- **Transparent** — every pipeline stage is visible in the live trace, and all prompts/models are under your control.
- **Extensible** — clean modular stages make it easy to add retrieval strategies, metrics, and guardrails.

It is currently best suited for **single-user local use and experimentation** rather than multi-user production workloads.

---

<div align="center">

**Built with FastAPI · LangChain · Chroma · Granite Embeddings · OpenRouter**

</div>
