"""Turn loaded documents into a Fact Ledger - deterministically, with no LLM.

Rules:
- Paragraphs are split into sentences; bullet points stay separate.
- Lines broken mid-sentence (common in PDFs) are joined back together.
- Common abbreviations (Rs., e.g., Dr. ...) do not end a sentence.
- Very short fragments (titles, page numbers) are dropped.
- Each CSV row is kept as one fact.
- Exact duplicates are removed; IDs are assigned in a stable order.
"""

import re
from collections import Counter

from forgeai.core.schemas import Fact, FactLedger
from forgeai.ledger.loaders import Document

MIN_WORDS = 4

_ABBREVIATIONS = [
    "e.g.",
    "i.e.",
    "etc.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "No.",
    "Rs.",
    "vs.",
    "approx.",
]
_PLACEHOLDER = "<DOT>"
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪]|\d+[.)])\s+")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_into_statements(text: str) -> list[str]:
    """Split free text into clean, meaningful statements."""
    statements: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        for item in _join_wrapped_lines(paragraph):
            statements.extend(_split_sentences(item))
    cleaned = (_clean(statement) for statement in statements)
    return [statement for statement in cleaned if _is_meaningful(statement)]


def _join_wrapped_lines(paragraph: str) -> list[str]:
    """Join lines that were broken mid-sentence, but keep bullet points separate."""
    items: list[str] = []
    current: list[str] = []
    for line in paragraph.splitlines():
        if not line.strip():
            continue
        if _BULLET_RE.match(line) and current:
            items.append(" ".join(current))
            current = []
        current.append(line.strip())
    if current:
        items.append(" ".join(current))
    return items


def _split_sentences(text: str) -> list[str]:
    protected = text
    for abbreviation in _ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", _PLACEHOLDER))
    return [part.replace(_PLACEHOLDER, ".") for part in _SENTENCE_END_RE.split(protected)]


def _clean(statement: str) -> str:
    statement = _BULLET_RE.sub("", statement)
    return re.sub(r"\s+", " ", statement).strip()


def _is_meaningful(statement: str) -> bool:
    return len(statement.split()) >= MIN_WORDS and any(c.isalpha() for c in statement)


def build_ledger(documents: list[Document]) -> FactLedger:
    """Create a FactLedger with stable IDs F-001, F-002, ..."""
    facts: list[Fact] = []
    seen: set[str] = set()
    for document in documents:
        for section in document.sections:
            if document.doc_type == "csv":
                statements = [section.text]  # one row = one fact; never split rows
            else:
                statements = split_into_statements(section.text)
            for statement in statements:
                key = statement.lower()
                if key in seen:
                    continue
                seen.add(key)
                facts.append(
                    Fact(
                        fact_id=f"F-{len(facts) + 1:03d}",
                        text=statement,
                        source_doc=document.name,
                        location=section.location,
                        topic=section.heading,
                    )
                )
    return FactLedger(facts=facts)


def facts_per_document(ledger: FactLedger) -> dict[str, int]:
    """How many facts each document contributed (useful for the report)."""
    return dict(Counter(fact.source_doc for fact in ledger.facts))
