"""Text embeddings: turn text into vectors that capture meaning.

FastEmbedder -> real model (BAAI/bge-small-en-v1.5), runs on CPU.
HashEmbedder -> fake, instant, deterministic; used in unit tests.
"""

import hashlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from forgeai.core.retrieval.keyword import tokenize


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product = cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class FastEmbedder:
    """Real embeddings via fastembed. The model (~70 MB) downloads on first use."""

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        # Windows can't use symlinks without Developer Mode; silence that harmless warning
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding  # imported here because it is slow to import

        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            vectors = self._model.embed(missing)
            for text, vector in zip(missing, vectors, strict=True):
                self._cache[text] = np.asarray(vector, dtype=np.float32)
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(np.vstack([self._cache[text] for text in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models work better when questions are embedded in "query mode"
        vector = next(iter(self._model.query_embed([text])))
        return _normalize(np.asarray(vector, dtype=np.float32).reshape(1, -1))[0]


class HashEmbedder:
    """Fake embedder for tests: a 'bag of words' hashed into a fixed-size vector."""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                index = int(hashlib.md5(token.encode()).hexdigest(), 16) % self._dim
                matrix[row, index] += 1.0
        return _normalize(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
