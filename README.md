# Multimodal RAG over ArXiv Robotics Papers

A retrieval-augmented generation system over recent ArXiv robotics papers, built to compare a naive baseline against progressively more sophisticated retrieval and reasoning techniques.

**Status:** V1 — naive RAG baseline (ingest → retrieve → Groq LLM → Streamlit)

## The progression

| Version | Focus | Key additions |
|---|---|---|
| **V1** | Naive RAG baseline | PyMuPDF chunking, sentence-transformers, ChromaDB, top-k retrieval, Groq LLM (Llama 3.3 70B), Streamlit |
| **V2** | Smarter retrieval | BM25 + dense hybrid, cross-encoder re-ranker, HyDE query rewriting, Langfuse tracing |
| **V3** | Multimodal | Figure/table extraction, CLIP image embeddings, multimodal Gemini, FastAPI, Docker, deployed |
| V4 (later) | ColPali | Late-interaction over page images |

Each version is evaluated against the same held-out 50-question eval set so improvements are measurable, not anecdotal.

## Metrics tracked

- **Retrieval:** Hit Rate@5, MRR@10, Recall@10
- **Generation (RAGAS):** Faithfulness, Answer Relevancy, Context Precision, Context Recall
- **System:** p50 / p95 latency, $/query, tokens in/out
- **Quality:** Hallucination rate via LLM-as-judge

## Dataset

30 papers from `cs.RO` published 2025+, fetched from ArXiv. Held constant across V1/V2/V3.

## Getting started

```bash
# Install uv if you don't have it: https://docs.astral.sh/uv/
uv sync

# 1. Get the corpus (30 cs.RO PDFs + metadata.json)
uv run python scripts/download_papers.py

# 2. Add your Groq API key (free at https://console.groq.com/keys)
cp .env.example .env        # then paste your key into GROQ_API_KEY

# 3. Ingest: extract -> chunk -> embed -> ChromaDB
uv run python scripts/ingest.py --reset

# 4. Launch the UI
uv run streamlit run app.py
```

## V1 pipeline (naive baseline)

```
PDFs ──PyMuPDF──▶ fixed-size chunks ──all-MiniLM-L6-v2──▶ ChromaDB
                                                              │
question ──embed──▶ top-k cosine search ◀─────────────────────┘
                          │
                          ▼
              Groq LLM (grounded, cited) ──▶ answer + sources
```

Deliberately simple — fixed-size character chunking, single dense retriever, no
re-ranking. This is the measurable floor that V2 (hybrid + re-rank) and V3
(multimodal) improve on.

## Project layout

```
.
├── app.py               # Streamlit UI (ask, answer, cited sources)
├── data/                # gitignored — PDFs, metadata, ChromaDB index
├── evals/               # eval set + per-version results
├── scripts/             # download_papers.py, ingest.py
└── src/rag/             # importable package
    ├── config.py        # all tunable params (env-overridable)
    ├── chunking.py      # PDF text extraction + fixed-size chunking
    ├── embeddings.py    # sentence-transformers wrapper
    ├── index.py         # ChromaDB ingest + top-k search
    ├── generate.py      # Groq LLM, grounded + cited
    └── pipeline.py      # retrieve → generate (single entry point)
```
