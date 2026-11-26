"""Data shapes used inside the Builder room (intake + groundability guard)."""

from typing import Literal

from pydantic import Field

from forgeai.core.schemas import FactId, ForgeModel


# ---------- interview ----------
class ClarifyingQuestion(ForgeModel):
    question: str = Field(min_length=5)
    why: str = Field(min_length=3)
    default_answer: str = Field(min_length=1)


class ClarifyingQuestions(ForgeModel):
    """LLM output. The assignment allows at most 5 questions."""

    questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=5)


class QAPair(ForgeModel):
    question: str
    answer: str
    assumed: bool  # True = the stand-in accepted the default; False = a human answered


class IntakeTranscript(ForgeModel):
    questions: list[ClarifyingQuestion]
    answers: list[QAPair]


# ---------- requirements draft (LLM output, before the guard) ----------
RefusalSource = Literal["brief", "requester", "assumed_default", "safety"]


class RefusedTopic(ForgeModel):
    """A topic to refuse, plus WHO decided it. Guesses may not narrow the brief."""

    topic: str = Field(min_length=1)
    source: RefusalSource


class RequirementsDraft(ForgeModel):
    agent_name: str = Field(min_length=1)
    scope: str = Field(min_length=10)
    audience: str = Field(min_length=1)
    tone: str = Field(min_length=1)
    must_answer_topics: list[str] = Field(min_length=1, max_length=10)
    must_refuse_topics: list[RefusedTopic] = Field(default_factory=list)


# ---------- groundability guard ----------
class TopicVerdict(ForgeModel):
    """LLM output for one topic. fact_ids is plain str on purpose: we verify them ourselves."""

    topic: str
    supported: bool
    fact_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=3)


class GroundingVerdicts(ForgeModel):
    verdicts: list[TopicVerdict] = Field(default_factory=list)


class TopicGrounding(ForgeModel):
    """Our VERIFIED decision for one topic."""

    topic: str
    supported: bool
    fact_ids: list[FactId] = Field(default_factory=list)
    reason: str
    candidate_fact_ids: list[FactId] = Field(default_factory=list)


class GroundingReport(ForgeModel):
    topics: list[TopicGrounding] = Field(default_factory=list)
    uncovered_documents: list[str] = Field(
        default_factory=list,
        description="Documents that no supported topic uses (possible scope mistake)",
    )

    @property
    def supported_topics(self) -> list[TopicGrounding]:
        return [topic for topic in self.topics if topic.supported]

    @property
    def unsupported_topics(self) -> list[TopicGrounding]:
        return [topic for topic in self.topics if not topic.supported]
