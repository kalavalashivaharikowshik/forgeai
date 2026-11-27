"""The Agent Passport: the final agent plus honest evidence of its quality."""

from pydantic import Field

from forgeai.audit import Calibration, Scorecard
from forgeai.builder.generator import ToolDecision
from forgeai.core.schemas import ForgeModel, GapFlag, RetrievalConfig
from forgeai.exam import ExamReport
from forgeai.optimizer import AblationReport, IterationLog


class VersionScore(ForgeModel):
    version: int
    label: str
    practice: float | None = None
    hidden: float | None = None
    overall: float | None = None
    cases: int = 0


class RemainingFailure(ForgeModel):
    case_id: str
    category: str
    split: str
    diagnosis: str
    evidence: str
    question: str
    key_points: list[str] = Field(default_factory=list)
    answer: str = ""
    persisted_after_fix: bool = False  # a targeted patch addressed it, and it still fails


class Passport(ForgeModel):
    agent_name: str
    final_version: int
    generated_at: str
    headline: str
    models: dict[str, str] = Field(default_factory=dict)
    documents: list[str] = Field(default_factory=list)
    fact_count: int = 0
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    gaps: list[GapFlag] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    uncovered_documents: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    tool_decisions: list[ToolDecision] = Field(default_factory=list)
    retrieval: RetrievalConfig
    system_prompt: str
    exam: ExamReport | None = None
    calibration: Calibration
    baseline: Scorecard
    final: Scorecard
    scores: list[VersionScore] = Field(default_factory=list)
    iterations: list[IterationLog] = Field(default_factory=list)
    stop_reason: str = ""
    ablation: AblationReport | None = None
    remaining_failures: list[RemainingFailure] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
