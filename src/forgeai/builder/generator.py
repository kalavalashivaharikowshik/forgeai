"""Agent generator: requirements + grounding + documents -> AgentGenome (v0).

The LLM drafts the creative parts; code enforces everything that must be true:
fixed grounding rule, contract-based output format, complete topic lists,
deterministic retrieval settings and verified tool choices.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from forgeai.builder.guard import clean_topic
from forgeai.builder.models import GroundingReport
from forgeai.config import Settings
from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt
from forgeai.core.schemas import (
    AgentGenome,
    FactLedger,
    ForgeModel,
    OutputContract,
    PromptBlocks,
    Requirements,
    RetrievalConfig,
    ToolName,
    ToolSpec,
)
from forgeai.core.tools import TOOL_CATALOG, available_tool_names

MAX_PROMPT_WORDS = 400  # every prompt word is paid on EVERY agent call
WEATHER_WORDS = ("weather", "forecast", "temperature", "rain", "wind", "climate", "storm")
_TOPIC_SPLIT_RE = re.compile(r"[,;/]")

# Code-owned text: safety-critical, and the judge relies on it. Never paraphrased by an LLM.
GROUNDING_RULE = (
    "Answer ONLY with information from the CONTEXT provided with each question. "
    "Every factual statement must be supported by that context. "
    "Cite the chunk ids you used, for example [C-0003]. "
    "Never use outside knowledge and never guess numbers, dates or names. "
    "If the question could refer to several different records (for example two items with "
    "similar names), list each matching record with its details instead of picking one. "
    "If the context does not contain the answer, decline using the refusal message."
)


# ---------- LLM output and report models ----------
class ToolProposal(ForgeModel):
    name: str  # plain str on purpose: we verify it against the registry ourselves
    topic: str
    justification: str = Field(min_length=5)


class GenomeDraft(ForgeModel):
    role: str = Field(min_length=10)
    scope: str = Field(min_length=10)
    tone: str = Field(min_length=3)
    refusal_rules: str = Field(min_length=10)
    tools: list[ToolProposal] = Field(default_factory=list, max_length=4)


class ToolDecision(ForgeModel):
    tool: str
    topic: str
    accepted: bool
    reason: str


class GenerationReport(ForgeModel):
    tool_decisions: list[ToolDecision] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    system_prompt_words: int = 0


@dataclass
class GenerationResult:
    genome: AgentGenome
    report: GenerationReport


# ---------- deterministic parts ----------
def choose_retrieval(ledger: FactLedger) -> RetrievalConfig:
    """Chunks of ~4 facts with ~1 fact of overlap, hybrid search. The optimizer tunes it later."""
    if not ledger.facts:
        return RetrievalConfig()
    average_words = sum(len(fact.text.split()) for fact in ledger.facts) / len(ledger.facts)
    chunk_size = int(min(max(average_words * 4, 60), 200))
    overlap = int(min(average_words, chunk_size // 4))
    return RetrievalConfig(
        chunk_size=chunk_size, chunk_overlap=overlap, top_k=4, search_mode="hybrid"
    )


def output_format_block(contract: OutputContract) -> str:
    parts = [f"Keep answers under {contract.max_answer_words} words."]
    if contract.require_sources:
        parts.append("Always list the chunk ids you used as citations.")
    if contract.allow_refusal:
        parts.append(
            "When you must decline, set refused to true and start your answer with: "
            f'"{contract.refusal_message}" You may add one short sentence on who to contact.'
        )
    return " ".join(parts)


def ensure_mentions(text: str, topics: list[str], lead: str) -> str:
    """Append any topic the LLM forgot to name, so no topic is ever silently missing."""
    missing = [topic for topic in topics if topic.lower() not in text.lower()]
    return f"{text} {lead}: {', '.join(missing)}." if missing else text


# ---------- tool verification ----------
def _mentions_weather(requirements: Requirements) -> bool:
    text = " ".join([requirements.scope, *requirements.must_answer_topics]).lower()
    return any(word in text for word in WEATHER_WORDS)


def _topic_backed_by_csv(topic: str, grounding: GroundingReport, ledger: FactLedger) -> bool:
    for grounded in grounding.supported_topics:
        if grounded.topic.lower() == topic.lower():
            return any(
                (fact := ledger.get(fid)) is not None and fact.source_doc.lower().endswith(".csv")
                for fid in grounded.fact_ids
            )
    return False


def _linked_topics(raw_topic: str, must_answer: set[str]) -> list[str]:
    """Topics a proposal links to. Accepts one topic, or several separated by , ; /

    The whole string is checked first, so a real topic like "gifts and conflicts of interest"
    is never split apart.
    """
    whole = clean_topic(raw_topic)
    if whole.lower() in must_answer:
        return [whole]
    parts = [clean_topic(part) for part in _TOPIC_SPLIT_RE.split(raw_topic)]
    return [part for part in parts if part and part.lower() in must_answer]


def verify_tools(
    proposals: list[ToolProposal],
    *,
    available: list[ToolName],
    requirements: Requirements,
    grounding: GroundingReport,
    ledger: FactLedger,
) -> tuple[list[ToolSpec], list[ToolDecision]]:
    """Tools must earn their place: every proposal is checked by code, with a recorded reason."""
    must_answer = {topic.lower() for topic in requirements.must_answer_topics}
    accepted: list[ToolSpec] = []
    decisions: list[ToolDecision] = []
    seen: set[ToolName] = set()

    for proposal in proposals:
        linked = _linked_topics(proposal.topic, must_answer)
        label = ", ".join(linked) or clean_topic(proposal.topic)
        reason = ""
        try:
            tool = ToolName(proposal.name)
        except ValueError:
            reason = f"'{proposal.name}' is not in the tool registry"
        else:
            if tool in seen:
                reason = "duplicate proposal"
            elif tool not in available:
                reason = "not available for these documents"
            elif not linked:
                reason = f"linked topic '{label}' is not a must-answer topic"
            elif tool == ToolName.WEATHER and not _mentions_weather(requirements):
                reason = "the requirements never ask for live weather"
            elif tool == ToolName.CSV_LOOKUP and not any(
                _topic_backed_by_csv(topic, grounding, ledger) for topic in linked
            ):
                reason = f"topic '{label}' is not backed by any CSV document"

        if reason:
            decisions.append(
                ToolDecision(tool=proposal.name, topic=label, accepted=False, reason=reason)
            )
            continue
        seen.add(tool)
        accepted.append(ToolSpec(name=tool, justification=f"{label}: {proposal.justification}"))
        decisions.append(
            ToolDecision(tool=tool.value, topic=label, accepted=True, reason="verified")
        )
    return accepted, decisions


# ---------- assembly ----------
def assemble_genome(
    requirements: Requirements,
    draft: GenomeDraft,
    tools: list[ToolSpec],
    retrieval: RetrievalConfig,
    contract: OutputContract | None = None,
) -> AgentGenome:
    contract = contract or OutputContract()
    prompt = PromptBlocks(
        role=draft.role,
        scope=ensure_mentions(
            draft.scope, requirements.must_answer_topics, "You answer questions about"
        ),
        grounding_rule=GROUNDING_RULE,
        refusal_rules=ensure_mentions(
            draft.refusal_rules, requirements.must_refuse_topics, "You must decline questions about"
        ),
        tone=draft.tone,
        output_format=output_format_block(contract),
    )
    return AgentGenome(
        name=requirements.agent_name,
        version=0,
        prompt=prompt,
        retrieval=retrieval,
        tools=tools,
        output_contract=contract,
    )


def _sample_facts(grounding: GroundingReport, ledger: FactLedger, per_topic: int = 2) -> str:
    lines = []
    for topic in grounding.supported_topics:
        for fact_id in topic.fact_ids[:per_topic]:
            if (fact := ledger.get(fact_id)) is not None:
                lines.append(f"- [{topic.topic}] {fact.text}")
    return "\n".join(lines[:12]) or "(none)"


def generate_agent(
    requirements: Requirements,
    grounding: GroundingReport,
    ledger: FactLedger,
    docs_folder: Path,
    *,
    llm: LLMClient,
    settings: Settings,
) -> GenerationResult:
    available = available_tool_names(docs_folder)
    tools_text = "\n".join(f"- {name.value}: {TOOL_CATALOG[name]}" for name in available)
    requirements_text = json.dumps(
        requirements.model_dump(
            include={"scope", "audience", "tone", "must_answer_topics", "must_refuse_topics"}
        )
    )
    draft = generate_structured(
        llm,
        system=load_prompt("agent_generator"),
        user=(
            f"REQUIREMENTS:\n{requirements_text}\n\n"
            f"AVAILABLE TOOLS:\n{tools_text}\n\n"
            f"SAMPLE FACTS:\n{_sample_facts(grounding, ledger)}"
        ),
        schema=GenomeDraft,
        model=settings.factory_model,
        max_retries=settings.llm_max_retries,
    )

    tools, decisions = verify_tools(
        draft.tools,
        available=available,
        requirements=requirements,
        grounding=grounding,
        ledger=ledger,
    )
    genome = assemble_genome(requirements, draft, tools, choose_retrieval(ledger))

    words = len(genome.render_system_prompt().split())
    warnings = [f"Agent will refuse '{gap.topic}': {gap.reason}" for gap in requirements.gaps]
    warnings += [
        f"{doc} is not used by any must-answer topic" for doc in grounding.uncovered_documents
    ]
    if words > MAX_PROMPT_WORDS:
        warnings.append(f"System prompt is long ({words} words); every agent call pays for it.")

    report = GenerationReport(
        tool_decisions=decisions, warnings=warnings, system_prompt_words=words
    )
    return GenerationResult(genome=genome, report=report)


def save_generation(result: GenerationResult, run_dir: Path) -> None:
    result.genome.save(run_dir / "agent_v0.json")
    result.report.save(run_dir / "generation_report.json")
