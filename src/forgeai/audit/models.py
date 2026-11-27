"""Data shapes for grading: judge output, calibration, per-case results, scorecard."""

from typing import Literal

from pydantic import Field

from forgeai.core.schemas import EvalCategory, EvalSplit, ForgeModel
from forgeai.runner import AgentTrace


# ---------- LLM judge output ----------
class JudgeVerdict(ForgeModel):
    item: int
    key_points_met: list[bool] = Field(default_factory=list)
    unsupported_claim: bool
    reason: str = ""


class JudgeVerdicts(ForgeModel):
    items: list[JudgeVerdict] = Field(default_factory=list)


# ---------- calibration ----------
class CanaryResult(ForgeModel):
    kind: str
    question: str
    expected_pass: bool
    judged_pass: bool | None  # None = the judge's output was malformed


class Calibration(ForgeModel):
    canaries: list[CanaryResult] = Field(default_factory=list)
    agreement: float = 0.0
    trusted: bool = False


# ---------- results ----------
class CaseResult(ForgeModel):
    case_id: str
    category: EvalCategory
    split: EvalSplit
    passed: bool
    judged_by: Literal["rules", "llm"]
    checks: dict[str, bool] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class CategoryScore(ForgeModel):
    passed: int = 0
    total: int = 0


class Scorecard(ForgeModel):
    agent_version: int
    total: int
    passed: int
    score: float
    practice_score: float | None
    hidden_score: float | None
    by_category: dict[str, CategoryScore] = Field(default_factory=dict)
    judge_agreement: float
    judge_trusted: bool
    agent_tokens: int = 0
    judge_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)
    provider: str = ""
    agent_model: str = ""
    judge_model: str = ""


class TraceLog(ForgeModel):
    traces: list[AgentTrace] = Field(default_factory=list)


class ResultLog(ForgeModel):
    results: list[CaseResult] = Field(default_factory=list)
