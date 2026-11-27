"""Deterministic parts of the exam: which facts to test, key points, leaks, splits."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

from forgeai.builder.models import GroundingReport
from forgeai.core.retrieval import tokenize
from forgeai.core.schemas import EvalCase, EvalCategory, EvalSplit, Fact, FactLedger

_NUMBER_RE = re.compile(
    r"(?:Rs\.\s?|USD\s?)?\d[\d,.:]*"
    r"(?:\s?(?:per day|per night|days?|weeks?|months?|hours?|percent|am|pm))?",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    """A test case before verification (no id yet)."""

    category: EvalCategory
    question: str
    facts: list[Fact] = field(default_factory=list)
    key_points: list[str] = field(default_factory=list)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def _has_digit(fact: Fact) -> bool:
    return any(character.isdigit() for character in fact.text)


def eligible_facts(ledger: FactLedger, grounding: GroundingReport) -> list[Fact]:
    """Only test documents that the requirements actually cover (in-scope documents)."""
    covered = {
        fact.source_doc
        for topic in grounding.supported_topics
        for fact_id in topic.fact_ids
        if (fact := ledger.get(fact_id)) is not None
    }
    return [fact for fact in ledger.facts if fact.source_doc in covered]


def pick_facts(facts: list[Fact], count: int, *, exclude: set[str] | None = None) -> list[Fact]:
    """Round-robin across documents (good spread), preferring concrete facts with numbers."""
    exclude = exclude or set()
    by_doc: dict[str, list[Fact]] = {}
    for fact in facts:
        if fact.fact_id not in exclude:
            by_doc.setdefault(fact.source_doc, []).append(fact)
    queues = [sorted(group, key=lambda f: not _has_digit(f)) for group in by_doc.values()]
    picked: list[Fact] = []
    while len(picked) < count and any(queues):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop(0))
    return picked


def _content_tokens(fact: Fact) -> set[str]:
    """For CSV rows, ignore column names (they appear in every row) and keep the values."""
    text = fact.text
    if fact.source_doc.lower().endswith(".csv"):
        text = " ".join(part.split(":", 1)[-1] for part in text.split(";"))
    return set(tokenize(text))


def pick_multi_doc_pairs(
    facts: list[Fact], count: int, min_overlap: int = 2
) -> list[tuple[Fact, Fact]]:
    """Pairs of facts from DIFFERENT documents that share words (likely related)."""
    tokens = {fact.fact_id: _content_tokens(fact) for fact in facts}
    scored: list[tuple[int, Fact, Fact]] = []
    for index, first in enumerate(facts):
        for second in facts[index + 1 :]:
            if first.source_doc == second.source_doc:
                continue
            overlap = len(tokens[first.fact_id] & tokens[second.fact_id])
            if overlap >= min_overlap:
                scored.append((overlap, first, second))
    scored.sort(key=lambda item: (-item[0], item[1].fact_id, item[2].fact_id))

    used: set[str] = set()
    pairs: list[tuple[Fact, Fact]] = []
    for _overlap, first, second in scored:
        if len(pairs) == count:
            break
        if first.fact_id in used or second.fact_id in used:
            continue
        used.update({first.fact_id, second.fact_id})
        pairs.append((first, second))
    return pairs


def verified_key_points(proposed: list[str], facts: list[Fact]) -> list[str]:
    """Keep only key points that really appear in the facts (distrust the LLM)."""
    source = normalize(" ".join(fact.text for fact in facts))
    kept = [point.strip() for point in proposed if point.strip() and normalize(point) in source]
    return list(dict.fromkeys(kept))[:3]


def fallback_key_points(facts: list[Fact], limit: int = 2) -> list[str]:
    """Numbers/amounts taken straight from the facts: first one per fact, then the rest."""
    per_fact = [
        [match.group(0).strip(" .,:") for match in _NUMBER_RE.finditer(fact.text)] for fact in facts
    ]
    ordered = [values[0] for values in per_fact if values] + [
        value for values in per_fact for value in values[1:]
    ]
    return list(dict.fromkeys(value for value in ordered if value))[:limit]


def is_leaky(question: str, key_points: list[str]) -> bool:
    """True when the question already contains every expected answer phrase."""
    text = normalize(question)
    return bool(key_points) and all(normalize(point) in text for point in key_points)


def assign_splits(cases: list[EvalCase], holdout_ratio: float) -> list[EvalCase]:
    """Stratified, deterministic split: every category with 2+ cases gets hidden cases."""
    hidden: set[str] = set()
    by_category: dict[EvalCategory, list[EvalCase]] = {}
    for case in cases:
        by_category.setdefault(case.category, []).append(case)
    for group in by_category.values():
        if len(group) < 2:
            continue
        hidden_count = max(1, round(len(group) * holdout_ratio))
        ordered = sorted(
            group, key=lambda c: hashlib.sha256(c.question.encode("utf-8")).hexdigest()
        )
        hidden.update(case.case_id for case in ordered[:hidden_count])
    return [
        case.model_copy(
            update={"split": EvalSplit.HIDDEN if case.case_id in hidden else EvalSplit.PRACTICE}
        )
        for case in cases
    ]


def cover_every_fact(points: list[str], facts: list[Fact]) -> list[str]:
    """Multi-doc cases: make sure EVERY fact contributes at least one key point."""
    result = list(points)
    for fact in facts:
        text = normalize(fact.text)
        if not any(normalize(point) in text for point in result):
            extra = fallback_key_points([fact], limit=1)
            if extra:
                result.append(extra[0])
    return result
