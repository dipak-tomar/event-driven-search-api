"""Text chunking and embeddings."""
import hashlib
import math
import re
from functools import lru_cache

from app.config import settings
from app.models import DIMENSIONS


def chunk(text: str, words: int = 120, overlap: int = 20) -> list[str]:
    tokens = text.split()
    step = words - overlap
    return [" ".join(tokens[i:i + words]) for i in range(0, max(len(tokens) - overlap, 1), step)] if tokens else []


def hashed(text: str) -> list[float]:
    """Deterministic bag-of-words vector. Lexical only; used in tests and offline."""
    vector = [0.0] * DIMENSIONS
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(word.encode()).digest()
        vector[int.from_bytes(digest[:4], "big") % DIMENSIONS] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


@lru_cache
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding("BAAI/bge-small-en-v1.5")


def embed(texts: list[str]) -> list[list[float]]:
    if settings().embedder == "hash":
        return [hashed(t) for t in texts]
    return [vector.tolist() for vector in _model().embed(texts)]
