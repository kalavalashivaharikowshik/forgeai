"""Targeted fixes. Each one changes exactly ONE block or setting of the genome."""

from forgeai.builder.generator import ensure_mentions
from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt
from forgeai.core.schemas import AgentGenome, EvalCase, Requirements, RetrievalConfig
from forgeai.optimizer.models import CriticPatch, Diagnosis, Patch
from forgeai.runner import AgentTrace

STRICT_GROUNDING = (
    " Do not add details, examples or rules that are not written in the context, "
    "even if they seem helpful; answer only what was asked."
)
PRECISION = (
    " State figures (numbers, amounts, limits, dates) exactly as written in the context, "
    "and answer every part of a multi-part question."
)
MAX_TOP_K = 8
MAX_CHUNK_SIZE = 300

PatchResult = tuple[AgentGenome, Patch] | None


def _addressed(diagnoses: list[Diagnosis], category: str) -> list[str]:
    return [d.case_id for d in diagnoses if d.category == category]


def _with_block(genome: AgentGenome, block: str, text: str, version: int) -> AgentGenome:
    data = genome.model_dump()
    data["prompt"][block] = text
    data["version"] = version
    return AgentGenome.model_validate(data)  # re-validate the whole genome


def _retrieval_text(config: RetrievalConfig) -> str:
    return (
        f"chunk_size={config.chunk_size} overlap={config.chunk_overlap} "
        f"top_k={config.top_k} mode={config.search_mode}"
    )


def retrieval_patch(genome: AgentGenome, diagnoses: list[Diagnosis], version: int) -> PatchResult:
    """Ladder: retrieve more chunks first, then bigger chunks. None when exhausted."""
    old = genome.retrieval
    if old.top_k < MAX_TOP_K:
        new = old.model_copy(update={"top_k": min(old.top_k + 2, MAX_TOP_K)})
    elif old.chunk_size < MAX_CHUNK_SIZE:
        size = min(int(old.chunk_size * 1.5), MAX_CHUNK_SIZE)
        new = old.model_copy(
            update={"chunk_size": size, "chunk_overlap": min(old.chunk_overlap, size // 4)}
        )
    else:
        return None
    data = genome.model_dump()
    data["retrieval"] = new.model_dump()
    data["version"] = version
    patch = Patch(
        category="retrieval_miss",
        target="retrieval",
        before=_retrieval_text(old),
        after=_retrieval_text(new),
        reason="Expected facts were not retrieved, so the agent never saw them.",
        addressed_cases=_addressed(diagnoses, "retrieval_miss"),
    )
    return AgentGenome.model_validate(data), patch


def hallucination_patch(
    genome: AgentGenome, diagnoses: list[Diagnosis], version: int
) -> PatchResult:
    before = genome.prompt.grounding_rule
    if STRICT_GROUNDING.strip() in before:
        return None
    after = before + STRICT_GROUNDING
    patch = Patch(
        category="hallucination",
        target="prompt.grounding_rule",
        before=before,
        after=after,
        reason="Answers contained claims not supported by the context, or invented citations.",
        addressed_cases=_addressed(diagnoses, "hallucination"),
    )
    return _with_block(genome, "grounding_rule", after, version), patch


def prompt_defect_patch(
    genome: AgentGenome, diagnoses: list[Diagnosis], version: int
) -> PatchResult:
    before = genome.prompt.output_format
    if PRECISION.strip() in before:
        return None
    after = before + PRECISION
    patch = Patch(
        category="prompt_defect",
        target="prompt.output_format",
        before=before,
        after=after,
        reason=(
            "The right facts were retrieved, but answers dropped figures or parts of the question."
        ),
        addressed_cases=_addressed(diagnoses, "prompt_defect"),
    )
    return _with_block(genome, "output_format", after, version), patch


def critic_patch(
    genome: AgentGenome,
    diagnoses: list[Diagnosis],
    cases: dict[str, EvalCase],
    traces: dict[str, AgentTrace],
    requirements: Requirements,
    *,
    llm: LLMClient,
    model: str,
    version: int,
    max_retries: int = 2,
) -> PatchResult:
    """LLM critic rewrites ONE block from failure evidence; code keeps every topic named."""
    relevant = [d for d in diagnoses if d.category == "wrong_refusal"]
    if not relevant:
        return None
    missed_refusal = any(cases[d.case_id].should_refuse for d in relevant)
    block = "refusal_rules" if missed_refusal else "scope"
    topics = requirements.must_refuse_topics if missed_refusal else requirements.must_answer_topics
    lead = "You must decline questions about" if missed_refusal else "You answer questions about"

    lines = []
    for diagnosis in relevant:
        trace = traces[diagnosis.case_id]
        did = "refused" if trace.refused else f"answered: {trace.answer[:200]}"
        lines.append(
            f"- QUESTION: {cases[diagnosis.case_id].question}\n"
            f"  ASSISTANT {did}\n  PROBLEM: {diagnosis.evidence}"
        )
    before = getattr(genome.prompt, block)
    user = (
        f"BLOCK NAME: {block}\nCURRENT TEXT:\n{before}\n\n"
        f"MUST ANSWER: {', '.join(requirements.must_answer_topics)}\n"
        f"MUST REFUSE: {', '.join(requirements.must_refuse_topics) or '-'}\n\n"
        "FAILURES:\n" + "\n".join(lines)
    )
    critic = generate_structured(
        llm,
        system=load_prompt("critic_patch"),
        user=user,
        schema=CriticPatch,
        model=model,
        max_retries=max_retries,
    )
    after = ensure_mentions(critic.new_text, topics, lead)
    patch = Patch(
        category="wrong_refusal",
        target=f"prompt.{block}",
        before=before,
        after=after,
        reason=critic.rationale or "Refusal behaviour did not match the requirements.",
        addressed_cases=[d.case_id for d in relevant],
    )
    return _with_block(genome, block, after, version), patch
