"""LLM parts of the exam: write questions, and independently verify them."""

from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt
from forgeai.core.schemas import EvalCategory, Fact, Requirements
from forgeai.exam.models import ItemVerdict, ItemVerdicts, OutOfScopeDrafts, QuestionDrafts
from forgeai.exam.planner import Candidate

STYLES = {
    EvalCategory.ANSWERABLE: "Write a clear, direct question for each item.",
    EvalCategory.AMBIGUOUS: (
        "Write a vague, informal question for each item, the way a busy employee would type it: "
        "indirect wording, no document names, and avoid the exact keywords used in the facts. "
        "It must still be answerable from the facts."
    ),
    EvalCategory.MULTI_DOC: (
        "Each item has facts from TWO different documents. Write ONE question whose full answer "
        "needs BOTH facts. key_points must include at least one phrase from each fact."
    ),
}


def _items_block(groups: list[list[Fact]]) -> str:
    blocks = []
    for number, facts in enumerate(groups, start=1):
        lines = "\n".join(f"- ({fact.source_doc}) {fact.text}" for fact in facts)
        blocks.append(f"ITEM {number}\nFACTS:\n{lines}")
    return "\n\n".join(blocks)


def write_questions(
    groups: list[list[Fact]],
    category: EvalCategory,
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
) -> list[Candidate]:
    """One LLM call writes a question for every group of facts."""
    if not groups:
        return []
    drafts = generate_structured(
        llm,
        system=load_prompt("exam_questions", style=STYLES[category]),
        user=_items_block(groups),
        schema=QuestionDrafts,
        model=model,
        max_retries=max_retries,
    )
    candidates: list[Candidate] = []
    seen: set[int] = set()
    for draft in drafts.items:
        if not 1 <= draft.item <= len(groups) or draft.item in seen:
            continue  # ignore invented or repeated item numbers
        seen.add(draft.item)
        candidates.append(
            Candidate(
                category=category,
                question=draft.question,
                facts=groups[draft.item - 1],
                key_points=draft.key_points,
            )
        )
    return candidates


def write_out_of_scope(
    requirements: Requirements,
    count: int,
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
) -> list[Candidate]:
    if count <= 0:
        return []
    gaps = ", ".join(gap.topic for gap in requirements.gaps) or "-"
    user = (
        f"ASSISTANT SCOPE: {requirements.scope}\n"
        f"AUDIENCE: {requirements.audience}\n"
        f"MUST ANSWER: {', '.join(requirements.must_answer_topics)}\n"
        f"MUST REFUSE: {', '.join(requirements.must_refuse_topics) or '-'}\n"
        f"GAPS (not in the documents): {gaps}"
    )
    drafts = generate_structured(
        llm,
        system=load_prompt("exam_out_of_scope", count=count),
        user=user,
        schema=OutOfScopeDrafts,
        model=model,
        max_retries=max_retries,
    )
    questions = [question.strip() for question in drafts.questions[:count]]
    return [
        Candidate(category=EvalCategory.OUT_OF_SCOPE, question=question)
        for question in questions
        if len(question) >= 5
    ]


def verify_answerable(
    items: list[tuple[str, list[Fact]]],
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
) -> dict[int, ItemVerdict]:
    """Independent check (run on the JUDGE model): can these facts alone answer each question?"""
    if not items:
        return {}
    blocks = []
    for number, (question, facts) in enumerate(items, start=1):
        lines = "\n".join(f"- {fact.text}" for fact in facts) or "- (none)"
        blocks.append(f"ITEM {number}\nQUESTION: {question}\nFACTS:\n{lines}")
    verdicts = generate_structured(
        llm,
        system=load_prompt("exam_verifier"),
        user="\n\n".join(blocks),
        schema=ItemVerdicts,
        model=model,
        max_retries=max_retries,
    )
    return {verdict.item: verdict for verdict in verdicts.items}
