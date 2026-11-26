"""Builder room, part 1: intake interviewer + groundability guard."""

from forgeai.builder.doc_map import build_doc_map
from forgeai.builder.guard import (
    GroundabilityError,
    ScopedDraft,
    apply_scope_policy,
    build_requirements,
    check_groundability,
    clean_topic,
    find_uncovered_documents,
)
from forgeai.builder.intake import draft_requirements, generate_questions, interview
from forgeai.builder.models import (
    ClarifyingQuestion,
    ClarifyingQuestions,
    GroundingReport,
    GroundingVerdicts,
    IntakeTranscript,
    QAPair,
    RefusedTopic,
    RequirementsDraft,
    TopicGrounding,
    TopicVerdict,
)
from forgeai.builder.pipeline import IntakeResult, run_intake, save_intake
from forgeai.builder.requester import (
    ConsoleRequester,
    Requester,
    ScriptedRequester,
    StandInRequester,
)

__all__ = [
    "ClarifyingQuestion",
    "ClarifyingQuestions",
    "ConsoleRequester",
    "GroundabilityError",
    "GroundingReport",
    "GroundingVerdicts",
    "IntakeResult",
    "IntakeTranscript",
    "QAPair",
    "RefusedTopic",
    "Requester",
    "RequirementsDraft",
    "ScopedDraft",
    "ScriptedRequester",
    "StandInRequester",
    "TopicGrounding",
    "TopicVerdict",
    "apply_scope_policy",
    "build_doc_map",
    "build_requirements",
    "check_groundability",
    "clean_topic",
    "draft_requirements",
    "find_uncovered_documents",
    "generate_questions",
    "interview",
    "run_intake",
    "save_intake",
]
