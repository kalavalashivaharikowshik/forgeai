"""Builder room, part 1: intake interviewer + groundability guard."""

from forgeai.builder.doc_map import build_doc_map
from forgeai.builder.guard import GroundabilityError, build_requirements, check_groundability
from forgeai.builder.intake import draft_requirements, generate_questions, interview
from forgeai.builder.models import (
    ClarifyingQuestion,
    ClarifyingQuestions,
    GroundingReport,
    GroundingVerdicts,
    IntakeTranscript,
    QAPair,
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
    "Requester",
    "RequirementsDraft",
    "ScriptedRequester",
    "StandInRequester",
    "TopicGrounding",
    "TopicVerdict",
    "build_doc_map",
    "build_requirements",
    "check_groundability",
    "draft_requirements",
    "generate_questions",
    "interview",
    "run_intake",
    "save_intake",
]
