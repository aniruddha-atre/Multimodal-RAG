"""
STEP 3 of RAG: store chunk vectors in a database and search them.

We use ChromaDB, a small "vector database". For each chunk it stores the text, its embedding vector, 
and some metadata. When we give it a query, it quickly finds the chunks whose vectors are closest 
— which are the most relevant pieces of text.
"""

from dataclasses import dataclass

import chromadb

from .chunking import Chunk
from .config import CONFIG
from .embeddings import embed_query, embed_texts


@dataclass
class Retrieved:
    """A chunk that came back from a search, plus how good the match was."""

    text: str
    arxiv_id: str
    page: int
    chunk_index: int
    distance: float    # how far the chunk is from the question. Smaller means more similar

    @property
    def score(self) -> float:

        # a similarity score where bigger is better. Distance 0 -> score 1.0.
        return 1.0 - self.distance


def get_collection(reset: bool = False) -> chromadb.Collection:
    """Open the ChromaDB collection that holds our chunks."""
    # PersistentClient saves the database to disk, so the index survives between runs.
    client = chromadb.PersistentClient(path=str(CONFIG.chroma_dir))

    # If reset=True, throw away any existing collection so we can rebuild it fresh.
    if reset:
        try:
            client.delete_collection(CONFIG.collection_name)
        except Exception:
            pass

    # We use cosine similarity to measure distances between our normalized embeddings.
    return client.get_or_create_collection(
        name=CONFIG.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(collection: chromadb.Collection, chunks: list[Chunk]) -> None:
    """Embed a list of chunks and save them into the collection."""
    if not chunks:
        return

    collection.upsert(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embed_texts([c.text for c in chunks]),
        metadatas=[
            {"arxiv_id": c.arxiv_id, "page": c.page, "chunk_index": c.chunk_index}
            for c in chunks
        ],
    )


def search(collection: chromadb.Collection, query: str, top_k: int = CONFIG.top_k) -> list[Retrieved]:
    """Find the top_k chunks most similar to the question."""
    # 1. turn the question into a embedding vector
    query_vector = embed_query(query)

    # 2. ask Chroma for the closest chunks
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]


    retrieved = []
    for text, meta, distance in zip(documents, metadatas, distances):
        retrieved.append(
            Retrieved(
                text=text,
                arxiv_id=meta["arxiv_id"],
                page=meta["page"],
                chunk_index=meta["chunk_index"],
                distance=distance,
            )
        )
    return retrieved
