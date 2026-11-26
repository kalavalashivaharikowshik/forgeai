"""Intake interviewer: questions -> interview -> requirements draft."""

from forgeai.builder.models import (
    ClarifyingQuestion,
    ClarifyingQuestions,
    QAPair,
    RequirementsDraft,
)
from forgeai.builder.requester import Requester
from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt


def generate_questions(
    llm: LLMClient,
    *,
    brief: str,
    doc_map: str,
    model: str,
    max_questions: int,
    max_retries: int = 2,
) -> list[ClarifyingQuestion]:
    if max_questions == 0:
        return []
    result = generate_structured(
        llm,
        system=load_prompt("intake_questions", max_questions=max_questions),
        user=f"BRIEF:\n{brief}\n\nDOCUMENT MAP:\n{doc_map}",
        schema=ClarifyingQuestions,
        model=model,
        max_retries=max_retries,
    )
    return result.questions[:max_questions]  # belt and braces: never more than allowed


def interview(questions: list[ClarifyingQuestion], requester: Requester) -> list[QAPair]:
    return [requester.answer(question) for question in questions]


def draft_requirements(
    llm: LLMClient,
    *,
    brief: str,
    doc_map: str,
    transcript: list[QAPair],
    model: str,
    max_retries: int = 2,
) -> RequirementsDraft:
    interview_text = "\n".join(
        f"Q: {qa.question}\nA: {qa.answer}{' (assumed default)' if qa.assumed else ''}"
        for qa in transcript
    )
    user = (
        f"BRIEF:\n{brief}\n\n"
        f"DOCUMENT MAP:\n{doc_map}\n\n"
        f"INTERVIEW:\n{interview_text or '(no questions were asked)'}"
    )
    return generate_structured(
        llm,
        system=load_prompt("intake_requirements"),
        user=user,
        schema=RequirementsDraft,
        model=model,
        max_retries=max_retries,
    )
