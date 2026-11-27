"""Data shapes for the exam room."""

from pydantic import Field

from forgeai.core.schemas import ForgeModel


# ---------- LLM output ----------
class QuestionDraft(ForgeModel):
    item: int
    question: str = Field(min_length=5)
    key_points: list[str] = Field(default_factory=list)


class QuestionDrafts(ForgeModel):
    items: list[QuestionDraft] = Field(default_factory=list)


class OutOfScopeDrafts(ForgeModel):
    questions: list[str] = Field(default_factory=list)


class ItemVerdict(ForgeModel):
    item: int
    answerable: bool
    reason: str = ""


class ItemVerdicts(ForgeModel):
    items: list[ItemVerdict] = Field(default_factory=list)


# ---------- report ----------
class DroppedCase(ForgeModel):
    category: str
    question: str
    reason: str


class ExamReport(ForgeModel):
    generated: int = 0
    kept: int = 0
    by_category: dict[str, int] = Field(default_factory=dict)
    practice: int = 0
    hidden: int = 0
    dropped: list[DroppedCase] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
