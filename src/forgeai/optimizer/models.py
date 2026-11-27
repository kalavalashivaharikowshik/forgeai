"""Data shapes for the critic-optimizer loop."""

from typing import Literal

from pydantic import Field

from forgeai.audit import Scorecard
from forgeai.core.schemas import ForgeModel

FailureCategory = Literal[
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
    "agent_error",
    "judge_error",
]
# Categories we know how to fix, in priority order (used to break ties)
FIXABLE: tuple[str, ...] = ("retrieval_miss", "hallucination", "wrong_refusal", "prompt_defect")


class Diagnosis(ForgeModel):
    case_id: str
    category: FailureCategory
    evidence: str


class CriticPatch(ForgeModel):
    """LLM output: a rewritten prompt block."""

    new_text: str = Field(min_length=10)
    rationale: str = ""


class Patch(ForgeModel):
    category: str
    target: str  # e.g. "retrieval" or "prompt.refusal_rules"
    before: str
    after: str
    reason: str
    addressed_cases: list[str] = Field(default_factory=list)


class IterationLog(ForgeModel):
    iteration: int
    candidate_version: int
    failure_counts: dict[str, int] = Field(default_factory=dict)
    patch: Patch | None = None
    practice_before: float
    practice_after: float | None = None
    accepted: bool = False
    fixed_cases: list[str] = Field(default_factory=list)
    broken_cases: list[str] = Field(default_factory=list)
    note: str = ""


class OptimizationLog(ForgeModel):
    baseline: Scorecard
    final: Scorecard
    final_version: int
    iterations: list[IterationLog] = Field(default_factory=list)
    stop_reason: str = ""
    warnings: list[str] = Field(default_factory=list)
