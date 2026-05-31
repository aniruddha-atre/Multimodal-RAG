"""
The full RAG pipeline, tying the steps together:

question  ->  search for relevant chunks  ->  ask Gemini to answer  ->  result
"""

import time
from dataclasses import dataclass

from .config import CONFIG
from .generate import generate_answer
from .index import Retrieved, get_collection, search


@dataclass
class RAGResult:
    """Everything produced by answering one question."""

    question: str
    answer: str
    sources: list[Retrieved]   # the chunks that were used to answer
    cited_ids: list[str]       # the distinct papers those chunks came from
    retrieval_ms: float        # how long the search took, in milliseconds
    generation_ms: float       # how long Gemini took, in milliseconds


def answer_question(question: str, top_k: int = CONFIG.top_k) -> RAGResult:
    """Run the whole pipeline for one question and return the result."""
    collection = get_collection()

    # Retrieval: find the most relevant chunks (and time how long it takes)
    start = time.perf_counter()
    sources = search(collection, question, top_k=top_k)
    retrieval_ms = (time.perf_counter() - start) * 1000

    # Generation: ask Gemini to write the answer from those chunks
    start = time.perf_counter()
    answer = generate_answer(question, sources)
    generation_ms = (time.perf_counter() - start) * 1000

    # collect the distinct papers we cited, keeping the order they appeared in
    cited_ids = []
    for source in sources:
        if source.arxiv_id not in cited_ids:
            cited_ids.append(source.arxiv_id)

    return RAGResult(
        question=question,
        answer=answer,
        sources=sources,
        cited_ids=cited_ids,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
    )
