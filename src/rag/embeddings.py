"""
STEP 2 of RAG: turn text chunks into embedding vectors.

We load the model only once (it takes a few seconds) and reuse it after that.
"""

from sentence_transformers import SentenceTransformer

from .config import CONFIG

# We store the loaded model here so we don't reload it on every call.
_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse the same one."""
    global _model
    if _model is None:
        print(f"Loading embedding model: {CONFIG.embed_model} ...")
        _model = SentenceTransformer(CONFIG.embed_model)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Turn a list of texts into a list of embeddings (one vector per text)."""
    model = get_model()
    vectors = model.encode(texts, normalize_embeddings=True)

    return vectors.tolist() # ChromaDB expects lists, not numpy arrays.


def embed_query(text: str) -> list[float]:
    """Turn a single question into one embedding vector."""
    # The model works on lists, so we wrap the question in a list, embed it,

    return embed_texts([text])[0]
