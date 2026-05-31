"""Streamlit UI for the basic RAG pipeline.

Run with:  uv run streamlit run scripts/app.py

Ask a question about the ingested ArXiv robotics papers; the app retrieves the
top-k chunks, generates a grounded answer with the LLM, and shows the cited
sources. A "compare" toggle puts the RAG answer next to a context-free LLM
answer, to highlight the difference.
"""

from __future__ import annotations

import json

import streamlit as st

from rag.config import CONFIG
from rag.generate import generate_direct
from rag.pipeline import answer_question


@st.cache_data
def load_titles() -> dict[str, str]:
    if not CONFIG.metadata_path.exists():
        return {}
    records = json.loads(CONFIG.metadata_path.read_text())
    return {r["arxiv_id"]: r["title"] for r in records}


def main() -> None:
    st.set_page_config(page_title="Multimodal RAG — V1", page_icon="📄", layout="wide")
    titles = load_titles()

    st.title("📄 Multimodal RAG over ArXiv Robotics — V1 (baseline)")
    st.caption(
        f"PyMuPDF chunking → all-MiniLM-L6-v2 → ChromaDB → top-{CONFIG.top_k} → "
        f"{CONFIG.llm_model}"
    )

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-k chunks retrieved", 1, 15, CONFIG.top_k)
        compare = st.toggle("Compare with context-free LLM", value=False,
                            help="Ask the LLM the same question with no retrieved context.")
        st.divider()
        st.caption(f"Corpus: {len(titles)} papers • Collection: `{CONFIG.collection_name}`")

    question = st.text_input(
        "Ask a question about the papers",
        placeholder="e.g. What approach does the surgical-robotics paper take to kinematic data?",
    )

    if not question:
        return

    try:
        with st.spinner("Retrieving + generating…"):
            result = answer_question(question, top_k=top_k)
    except RuntimeError as e:
        # e.g. the Groq API key is missing — show a friendly message instead of crashing.
        st.error(str(e))
        return

    cols = st.columns(2) if compare else [st.container()]

    with cols[0]:
        if compare:
            st.subheader("🟢 RAG (grounded in corpus)")
        st.markdown(result.answer)
        st.caption(
            f"Retrieval {result.retrieval_ms:.0f} ms · Generation "
            f"{result.generation_ms:.0f} ms · {len(result.sources)} chunks · "
            f"{len(result.cited_ids)} papers"
        )

    if compare:
        with cols[1]:
            st.subheader("🔴 LLM (no context)")
            with st.spinner("Asking the LLM directly…"):
                st.markdown(generate_direct(question))
            st.caption("No retrieval — may hallucinate paper-specific details.")

    st.divider()
    st.subheader("Retrieved sources")
    for i, s in enumerate(result.sources, 1):
        title = titles.get(s.arxiv_id, "(unknown title)")
        with st.expander(f"{i}. [{s.arxiv_id} p.{s.page}] {title}  —  score {s.score:.3f}"):
            st.text(s.text)


if __name__ == "__main__":
    main()
