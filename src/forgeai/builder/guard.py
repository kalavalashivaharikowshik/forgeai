"""Groundability guard: can the documents actually support each must-answer topic?

1. Retrieve candidate facts for each topic (deterministic).
2. Ask the LLM, in ONE call for all topics, which facts support which topic.
3. VERIFY: support only counts if the LLM cites facts we actually showed it.
"""

import re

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
        fact_ids = sorted(retrieved_fact_ids(retriever.search(topic)))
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
    by_topic = {verdict.topic.strip().lower(): verdict for verdict in verdicts.verdicts}
    return GroundingReport(
        topics=[
            _verify(topic, by_topic.get(topic.strip().lower()), candidates[topic])
            for topic in topics
        ]
    )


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


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "assistant"


def build_requirements(
    draft: RequirementsDraft, report: GroundingReport, transcript: list[QAPair]
) -> Requirements:
    """Combine the draft with the guard's findings and the interview's assumptions."""
    unsupported = report.unsupported_topics
    unsupported_names = {topic.topic.lower() for topic in unsupported}
    draft_refuse = {topic.lower() for topic in draft.must_refuse_topics}

    # If the LLM put a topic in BOTH lists, be conservative: refuse it.
    must_answer = list(
        dict.fromkeys(
            topic
            for topic in draft.must_answer_topics
            if topic.lower() not in unsupported_names and topic.lower() not in draft_refuse
        )
    )
    if not must_answer:
        names = ", ".join(draft.must_answer_topics)
        raise GroundabilityError(f"The documents cannot support any requested topic: {names}")

    answer_names = {topic.lower() for topic in must_answer}
    must_refuse = [
        topic
        for topic in dict.fromkeys([*draft.must_refuse_topics, *(t.topic for t in unsupported)])
        if topic.lower() not in answer_names
    ]
    return Requirements(
        agent_name=_slug(draft.agent_name),
        scope=draft.scope,
        audience=draft.audience,
        tone=draft.tone,
        must_answer_topics=must_answer,
        must_refuse_topics=must_refuse,
        assumptions=[f"{qa.question} -> {qa.answer}" for qa in transcript if qa.assumed],
        gaps=[GapFlag(topic=topic.topic, reason=topic.reason) for topic in unsupported],
    )
