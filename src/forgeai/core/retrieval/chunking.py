"""Build retrieval chunks by grouping whole facts from the ledger.

Because chunks are made of facts, a chunk never cuts a sentence in half,
and every chunk knows exactly which fact IDs it contains.
"""

from dataclasses import dataclass

from forgeai.core.schemas import Fact, FactLedger, RetrievalConfig


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. "C-0003"
    doc_name: str
    location: str  # e.g. "section: Annual leave, section: Sick leave"
    text: str
    fact_ids: tuple[str, ...]


def _word_count(fact: Fact) -> int:
    return len(fact.text.split())


def chunk_ledger(ledger: FactLedger, config: RetrievalConfig) -> list[Chunk]:
    """Group consecutive facts of the same document into chunks of ~chunk_size words."""
    facts_by_doc: dict[str, list[Fact]] = {}
    for fact in ledger.facts:
        facts_by_doc.setdefault(fact.source_doc, []).append(fact)

    chunks: list[Chunk] = []
    for doc_name, facts in facts_by_doc.items():
        start = 0
        while start < len(facts):
            # 1) Grow the chunk until adding the next fact would exceed chunk_size.
            #    A chunk always gets at least one fact, even a very long one.
            end = start
            words = 0
            while end < len(facts) and (
                end == start or words + _word_count(facts[end]) <= config.chunk_size
            ):
                words += _word_count(facts[end])
                end += 1
            chunks.append(_make_chunk(len(chunks) + 1, doc_name, facts[start:end]))
            if end >= len(facts):
                break

            # 2) Step back to create overlap, but always move forward by >= 1 fact.
            next_start = end
            overlap_words = 0
            while (
                next_start - 1 > start
                and overlap_words + _word_count(facts[next_start - 1]) <= config.chunk_overlap
            ):
                next_start -= 1
                overlap_words += _word_count(facts[next_start])
            start = next_start
    return chunks


def _make_chunk(number: int, doc_name: str, facts: list[Fact]) -> Chunk:
    locations = list(dict.fromkeys(fact.location for fact in facts if fact.location))
    return Chunk(
        chunk_id=f"C-{number:04d}",
        doc_name=doc_name,
        location=", ".join(locations),
        text="\n".join(fact.text for fact in facts),
        fact_ids=tuple(fact.fact_id for fact in facts),
    )
