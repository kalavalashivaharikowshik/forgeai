"""The Retriever: keyword, vector or hybrid search over ledger chunks."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from forgeai.core.retrieval.chunking import Chunk, chunk_ledger
from forgeai.core.retrieval.embeddings import Embedder
from forgeai.core.retrieval.keyword import BM25
from forgeai.core.schemas import FactLedger, RetrievalConfig

RRF_K = 60  # standard constant for Reciprocal Rank Fusion

Ranking = list[tuple[int, float]]  # (chunk index, score), best first


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, ledger: FactLedger, config: RetrievalConfig, embedder: Embedder) -> None:
        self.config = config
        self.chunks = chunk_ledger(ledger, config)
        self._embedder = embedder
        texts = [chunk.text for chunk in self.chunks]
        self._bm25 = BM25(texts)
        needs_vectors = config.search_mode != "keyword" and bool(texts)
        self._vectors = embedder.embed(texts) if needs_vectors else None

    def search(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        if not self.chunks:
            return []
        k = top_k or self.config.top_k
        mode = self.config.search_mode
        if mode == "keyword":
            ranking = self._rank_keyword(query)
        elif mode == "vector":
            ranking = self._rank_vector(query)
        else:
            ranking = _reciprocal_rank_fusion([self._rank_keyword(query), self._rank_vector(query)])
        return [SearchResult(self.chunks[index], score) for index, score in ranking[:k]]

    def _rank_keyword(self, query: str) -> Ranking:
        scores = self._bm25.scores(query)
        return _sort([(i, score) for i, score in enumerate(scores) if score > 0])

    def _rank_vector(self, query: str) -> Ranking:
        query_vector = self._embedder.embed_query(query)
        similarities = self._vectors @ query_vector
        return _sort([(i, float(similarity)) for i, similarity in enumerate(similarities)])


def _sort(ranking: Ranking) -> Ranking:
    # Highest score first; ties broken by chunk order so results are always the same
    return sorted(ranking, key=lambda item: (-item[1], item[0]))


def _reciprocal_rank_fusion(rankings: list[Ranking]) -> Ranking:
    """Combine rankings: being near the top of ANY list earns points."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (index, _score) in enumerate(ranking, start=1):
            fused[index] += 1.0 / (RRF_K + rank)
    return _sort(list(fused.items()))


def retrieved_fact_ids(results: list[SearchResult]) -> set[str]:
    """All fact IDs inside the retrieved chunks (used to detect retrieval misses)."""
    return {fact_id for result in results for fact_id in result.chunk.fact_ids}


def format_context(results: list[SearchResult]) -> str:
    """Turn search results into the context block the agent will read."""
    blocks = [
        f"[{r.chunk.chunk_id} | {r.chunk.doc_name}, {r.chunk.location}]\n{r.chunk.text}"
        for r in results
    ]
    return "\n\n".join(blocks)


__all__ = [
    "Retriever",
    "SearchResult",
    "format_context",
    "np",
    "retrieved_fact_ids",
]
