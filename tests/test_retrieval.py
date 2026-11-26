"""Unit tests for chunking and search. Uses HashEmbedder: no downloads needed."""

from itertools import pairwise

import numpy as np
import pytest

from forgeai.config import PROJECT_ROOT
from forgeai.core.retrieval import (
    BM25,
    HashEmbedder,
    Retriever,
    chunk_ledger,
    format_context,
    retrieved_fact_ids,
)
from forgeai.core.schemas import FactLedger, RetrievalConfig
from forgeai.ledger import build_ledger_from_folder

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"


@pytest.fixture(scope="module")
def ledger() -> FactLedger:
    return build_ledger_from_folder(SAMPLE_FOLDER)[0]


def make_config(**overrides) -> RetrievalConfig:
    data = {"chunk_size": 50, "chunk_overlap": 0, "top_k": 2, "search_mode": "hybrid"}
    data.update(overrides)
    return RetrievalConfig(**data)


# ---------- chunking ----------
def test_chunks_keep_facts_whole_and_cover_every_fact(ledger):
    chunks = chunk_ledger(ledger, make_config())
    covered = {fact_id for chunk in chunks for fact_id in chunk.fact_ids}
    assert covered == {fact.fact_id for fact in ledger.facts}
    for chunk in chunks:
        for fact_id in chunk.fact_ids:
            assert ledger.get(fact_id).text in chunk.text
    assert chunks[0].chunk_id == "C-0001"


def test_chunks_respect_word_budget(ledger):
    for chunk in chunk_ledger(ledger, make_config()):
        words = sum(len(ledger.get(fact_id).text.split()) for fact_id in chunk.fact_ids)
        assert words <= 50 or len(chunk.fact_ids) == 1


def test_chunk_overlap_shares_facts(ledger):
    chunks = chunk_ledger(ledger, make_config(chunk_overlap=20))
    shared = [
        set(a.fact_ids) & set(b.fact_ids) for a, b in pairwise(chunks) if a.doc_name == b.doc_name
    ]
    assert any(shared)


def test_no_shared_facts_when_overlap_is_zero(ledger):
    chunks = chunk_ledger(ledger, make_config(chunk_overlap=0))
    all_ids = [fact_id for chunk in chunks for fact_id in chunk.fact_ids]
    assert len(all_ids) == len(set(all_ids))


def test_chunks_never_mix_documents(ledger):
    for chunk in chunk_ledger(ledger, make_config()):
        assert {ledger.get(fact_id).source_doc for fact_id in chunk.fact_ids} == {chunk.doc_name}


# ---------- BM25 and embeddings ----------
def test_bm25_scores_matching_text_higher():
    bm25 = BM25(["sick leave is 12 days", "taxi fares are capped", "hotel stays reimbursed"])
    scores = bm25.scores("taxi")
    assert scores[1] > 0
    assert scores[0] == 0
    assert scores[2] == 0


def test_hash_embedder_is_deterministic_and_normalized():
    embedder = HashEmbedder()
    first = embedder.embed(["sick leave days"])
    second = embedder.embed(["sick leave days"])
    np.testing.assert_allclose(first, second)
    assert np.linalg.norm(first[0]) == pytest.approx(1.0)


# ---------- Retriever ----------
def test_keyword_search_finds_taxi_rule(ledger):
    retriever = Retriever(ledger, make_config(search_mode="keyword"), HashEmbedder())
    results = retriever.search("taxi fare limit")
    assert "taxi" in results[0].chunk.text.lower()


def test_vector_search_finds_sick_leave_rule(ledger):
    retriever = Retriever(ledger, make_config(search_mode="vector"), HashEmbedder())
    results = retriever.search("sick leave medical certificate")
    assert "medical certificate" in results[0].chunk.text


def test_hybrid_search_respects_top_k(ledger):
    retriever = Retriever(ledger, make_config(top_k=2), HashEmbedder())
    assert len(retriever.search("leave")) == 2
    assert len(retriever.search("leave", top_k=1)) == 1


def test_format_context_shows_chunk_ids_and_sources(ledger):
    retriever = Retriever(ledger, make_config(), HashEmbedder())
    context = format_context(retriever.search("taxi"))
    assert "[C-" in context
    assert "travel_policy.txt" in context


def test_retrieved_fact_ids_collects_all_ids(ledger):
    retriever = Retriever(ledger, make_config(), HashEmbedder())
    results = retriever.search("leave")
    expected = {fact_id for result in results for fact_id in result.chunk.fact_ids}
    assert retrieved_fact_ids(results) == expected


def test_empty_ledger_returns_no_results():
    retriever = Retriever(FactLedger(), make_config(), HashEmbedder())
    assert retriever.search("anything") == []
