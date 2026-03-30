"""
embedder.py — OpenAI text embeddings for keyword proximity and differentiation scoring.
"""
import os
import numpy as np
from openai import OpenAI

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


def embed(text: str) -> np.ndarray:
    """Embed a single text string. Returns a numpy array."""
    text = text[:8000]  # truncate to token limit
    resp = _get_client().embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return np.array(resp.data[0].embedding, dtype=np.float32)


def embed_batch(texts: list[str]) -> list[np.ndarray]:
    """Embed multiple texts in one API call."""
    texts = [t[:8000] for t in texts]
    resp = _get_client().embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [np.array(d.embedding, dtype=np.float32) for d in resp.data]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, returns float in [-1, 1]."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def max_similarity_to_corpus(content_embedding: np.ndarray, corpus: list[np.ndarray]) -> float:
    """Return the max cosine similarity between content and any page in the corpus."""
    if not corpus:
        return 0.0
    return max(cosine_similarity(content_embedding, page_emb) for page_emb in corpus)
