"""Groundability guard + scope policy.

1. Scope policy (code): an assumed default may not narrow the brief's scope.
2. Retrieve candidate facts for each must-answer topic (deterministic).
3. Ask the LLM, in ONE call for all topics, which facts support which topic.
4. VERIFY: support only counts if the LLM cites facts we actually showed it.
5. Coverage check (code): report documents that no supported topic uses.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from forgeai.builder.models import (
    GroundingReport,
    GroundingVerdicts,
    QAPair,
    RequirementsDraft,
    TopicGrounding,
    TopicVerdict,
)
from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt
from forgeai.core.retrieval import Embedder, Retriever, retrieved_fact_ids
from forgeai.core.schemas import FactLedger, GapFlag, Requirements, RetrievalConfig

# Small chunks (~3 facts each) so the candidate list stays short and precise
GUARD_RETRIEVAL = RetrievalConfig(chunk_size=50, chunk_overlap=0, top_k=3, search_mode="hybrid")


class GroundabilityError(Exception):
    """Raised when the documents cannot support ANY requested topic."""


@dataclass
class ScopedDraft:
    """Topic lists after the scope policy, plus notes explaining any override."""

    must_answer: list[str]
    must_refuse: list[str]
    notes: list[str] = field(default_factory=list)


def clean_topic(topic: str) -> str:
    """'annual_leave' -> 'annual leave' (small models love snake_case)."""
    return re.sub(r"[_\s]+", " ", topic).strip()


def _unique(items: Iterable[str]) -> list[str]:
    """Remove duplicates (ignoring upper/lower case), keeping the first spelling and order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item.lower() not in seen:
            seen.add(item.lower())
            result.append(item)
    return result


def apply_scope_policy(draft: RequirementsDraft) -> ScopedDraft:
    """Rule: a GUESS may never narrow the brief's scope.

    A topic refused only because of an assumed default goes back to must-answer.
    The guard then checks whether the documents really support it; if not, it
    becomes a gap and is refused anyway - so this can never cause hallucination.
    """
    must_answer = [clean_topic(topic) for topic in draft.must_answer_topics]
    must_refuse: list[str] = []
    notes: list[str] = []
    for refused in draft.must_refuse_topics:
        topic = clean_topic(refused.topic)
        if refused.source == "assumed_default":
            must_answer.append(topic)
            notes.append(
                f"Scope policy: kept '{topic}' in scope - it was excluded only by an "
                "assumed default, and assumptions may not narrow the brief."
            )
        else:
            must_refuse.append(topic)
    return ScopedDraft(_unique(must_answer), _unique(must_refuse), notes)


def _candidate_fact_ids(retriever: Retriever, topic: str) -> list[str]:
    """Top chunks for the topic, PLUS the best chunk of every document not yet shown.

    A topic phrased as an activity ("spare parts lookup") may not share words with the
    document that supports it (catalogue rows). Every document gets a chance to prove support.
    """
    ranked = retriever.search(topic, top_k=len(retriever.chunks))
    chosen = ranked[: GUARD_RETRIEVAL.top_k]
    shown_docs = {result.chunk.doc_name for result in chosen}
    for result in ranked[GUARD_RETRIEVAL.top_k :]:
        if result.chunk.doc_name not in shown_docs:
            chosen.append(result)
            shown_docs.add(result.chunk.doc_name)
    return sorted(retrieved_fact_ids(chosen))


_CALCULATION_RE = re.compile(r"\b(?:calculat\w*|comput\w*|totals?|sum|costs?|quotes?)\b", re.I)


def _calculation_verdict(
    topic: str, candidate_ids: list[str], ledger: FactLedger
) -> TopicVerdict | None:
    """A calculation topic needs numbers, not a sentence that states the answer.

    The calculator tool is always available and does the arithmetic, so if the documents
    provide numbers (prices, quantities, rates), the topic is groundable even when the
    LLM guard said no. Returns a verdict for _verify to check, or None to keep the LLM's.
    """
    if not _CALCULATION_RE.search(topic):
        return None
    numeric = [fid for fid in candidate_ids if any(ch.isdigit() for ch in ledger.get(fid).text)]
    if not numeric:
        return None
    return TopicVerdict(
        topic=topic,
        supported=True,
        fact_ids=numeric[:6],
        reason="Overruled by code: a calculation topic; the documents give the numbers "
        "and the calculator tool does the arithmetic.",
    )


def check_groundability(
    topics: list[str],
    ledger: FactLedger,
    *,
    llm: LLMClient,
    embedder: Embedder,
    model: str,
    max_retries: int = 2,
) -> GroundingReport:
    if not topics:
        return GroundingReport()

    retriever = Retriever(ledger, GUARD_RETRIEVAL, embedder)
    candidates: dict[str, list[str]] = {}
    blocks: list[str] = []
    for topic in topics:
        fact_ids = _candidate_fact_ids(retriever, topic)
        candidates[topic] = fact_ids
        facts_text = "\n".join(f"  {fid}: {ledger.get(fid).text}" for fid in fact_ids)
        blocks.append(f"TOPIC: {topic}\nCANDIDATE FACTS:\n{facts_text or '  (none found)'}")

    verdicts = generate_structured(
        llm,
        system=load_prompt("guard_grounding"),
        user="\n\n".join(blocks),
        schema=GroundingVerdicts,
        model=model,
        max_retries=max_retries,
    )
    by_topic = {clean_topic(v.topic).lower(): v for v in verdicts.verdicts}
    results: list[TopicGrounding] = []
    for topic in topics:
        result = _verify(topic, by_topic.get(topic.lower()), candidates[topic])
        if not result.supported:
            override = _calculation_verdict(topic, candidates[topic], ledger)
            if override is not None:
                result = _verify(topic, override, candidates[topic])
        results.append(result)
    return GroundingReport(topics=results)


def _verify(topic: str, verdict: TopicVerdict | None, candidate_ids: list[str]) -> TopicGrounding:
    """Distrust the LLM: 'supported' only counts with valid, shown fact IDs as proof."""
    if verdict is None:
        return TopicGrounding(
            topic=topic,
            supported=False,
            reason="The guard returned no verdict for this topic.",
            candidate_fact_ids=candidate_ids,
        )
    valid_ids = list(dict.fromkeys(fid for fid in verdict.fact_ids if fid in candidate_ids))
    if not verdict.supported:
        return TopicGrounding(
            topic=topic, supported=False, reason=verdict.reason, candidate_fact_ids=candidate_ids
        )
    if not valid_ids:
        return TopicGrounding(
            topic=topic,
            supported=False,
            reason="Marked as supported but cited no valid facts, so treated as unsupported.",
            candidate_fact_ids=candidate_ids,
        )
    return TopicGrounding(
        topic=topic,
        supported=True,
        fact_ids=valid_ids,
        reason=verdict.reason,
        candidate_fact_ids=candidate_ids,
    )


def find_uncovered_documents(report: GroundingReport, ledger: FactLedger) -> list[str]:
    """Documents that no SUPPORTED topic uses - a hint that the scope may be too narrow."""
    covered = {
        fact.source_doc
        for topic in report.supported_topics
        for fact_id in topic.fact_ids
        if (fact := ledger.get(fact_id)) is not None
    }
    all_docs = dict.fromkeys(fact.source_doc for fact in ledger.facts)
    return [doc for doc in all_docs if doc not in covered]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "assistant"


def build_requirements(
    draft: RequirementsDraft,
    scoped: ScopedDraft,
    report: GroundingReport,
    transcript: list[QAPair],
) -> Requirements:
    """Combine the draft, the scope policy, the guard's findings and the interview."""
    unsupported = report.unsupported_topics
    unsupported_names = {topic.topic.lower() for topic in unsupported}
    refuse_names = {topic.lower() for topic in scoped.must_refuse}

    # If a topic is in BOTH lists, be conservative: refuse it.
    must_answer = [
        topic
        for topic in scoped.must_answer
        if topic.lower() not in unsupported_names and topic.lower() not in refuse_names
    ]
    if not must_answer:
        names = ", ".join(scoped.must_answer)
        raise GroundabilityError(f"The documents cannot support any requested topic: {names}")

    answer_names = {topic.lower() for topic in must_answer}
    must_refuse = [
        topic
        for topic in _unique([*scoped.must_refuse, *(t.topic for t in unsupported)])
        if topic.lower() not in answer_names
    ]
    assumptions = [f"{qa.question} -> {qa.answer}" for qa in transcript if qa.assumed]
    return Requirements(
        agent_name=_slug(draft.agent_name),
        scope=draft.scope,
        audience=draft.audience,
        tone=draft.tone,
        must_answer_topics=must_answer,
        must_refuse_topics=must_refuse,
        assumptions=[*assumptions, *scoped.notes],
        gaps=[GapFlag(topic=topic.topic, reason=topic.reason) for topic in unsupported],
    )
