"""run_intake(): the whole Builder-room intake in order, plus saving the artifacts."""

from dataclasses import dataclass
from pathlib import Path

from forgeai.builder.doc_map import build_doc_map
from forgeai.builder.guard import (
    apply_scope_policy,
    build_requirements,
    check_groundability,
    find_uncovered_documents,
)
from forgeai.builder.intake import draft_requirements, generate_questions, interview
from forgeai.builder.models import ClarifyingQuestion, GroundingReport, IntakeTranscript, QAPair
from forgeai.builder.requester import Requester
from forgeai.config import Settings
from forgeai.core.llm import LLMClient
from forgeai.core.retrieval import Embedder
from forgeai.core.schemas import FactLedger, Requirements


@dataclass
class IntakeResult:
    requirements: Requirements
    grounding: GroundingReport
    questions: list[ClarifyingQuestion]
    transcript: list[QAPair]


def run_intake(
    brief: str,
    ledger: FactLedger,
    *,
    llm: LLMClient,
    embedder: Embedder,
    requester: Requester,
    settings: Settings,
) -> IntakeResult:
    doc_map = build_doc_map(ledger)
    questions = generate_questions(
        llm,
        brief=brief,
        doc_map=doc_map,
        model=settings.factory_model,
        max_questions=settings.max_clarifying_questions,
        max_retries=settings.llm_max_retries,
    )
    transcript = interview(questions, requester)
    draft = draft_requirements(
        llm,
        brief=brief,
        doc_map=doc_map,
        transcript=transcript,
        model=settings.factory_model,
        max_retries=settings.llm_max_retries,
    )
    scoped = apply_scope_policy(draft)
    grounding = check_groundability(
        scoped.must_answer,
        ledger,
        llm=llm,
        embedder=embedder,
        model=settings.factory_model,
        max_retries=settings.llm_max_retries,
    )
    grounding.uncovered_documents = find_uncovered_documents(grounding, ledger)
    requirements = build_requirements(draft, scoped, grounding, transcript)
    return IntakeResult(requirements, grounding, questions, transcript)


def save_intake(result: IntakeResult, run_dir: Path) -> None:
    """Write the intake artifacts (the assignment asks us to commit them)."""
    result.requirements.save(run_dir / "requirements.json")
    result.grounding.save(run_dir / "grounding.json")
    IntakeTranscript(questions=result.questions, answers=result.transcript).save(
        run_dir / "intake_transcript.json"
    )
