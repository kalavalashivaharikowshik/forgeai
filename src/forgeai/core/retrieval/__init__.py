"""Retrieval: chunk the fact ledger and search it.

Usage:
    from forgeai.core.retrieval import Retriever, get_embedder
    retriever = Retriever(ledger, genome.retrieval, get_embedder())
    results = retriever.search("How many sick days do I get?")
"""

from forgeai.config import Settings, get_settings
from forgeai.core.retrieval.chunking import Chunk, chunk_ledger
from forgeai.core.retrieval.embeddings import Embedder, FastEmbedder, HashEmbedder
from forgeai.core.retrieval.keyword import BM25, tokenize
from forgeai.core.retrieval.search import (
    Retriever,
    SearchResult,
    format_context,
    retrieved_fact_ids,
)


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Create the real embedder chosen in settings."""
    settings = settings or get_settings()
    return FastEmbedder(settings.embedding_model, cache_dir=settings.cache_dir / "fastembed")


__all__ = [
    "BM25",
    "Chunk",
    "Embedder",
    "FastEmbedder",
    "HashEmbedder",
    "Retriever",
    "SearchResult",
    "chunk_ledger",
    "format_context",
    "get_embedder",
    "retrieved_fact_ids",
    "tokenize",
]
