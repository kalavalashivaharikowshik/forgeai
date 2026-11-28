"""Exam room models: blind test cases with practice and hidden splits."""

from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from forgeai.core.schemas.base import ForgeModel
from forgeai.core.schemas.ledger import FactId


class EvalCategory(StrEnum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"
    MULTI_DOC = "multi_doc"


class EvalSplit(StrEnum):
    PRACTICE = "practice"  # the optimizer may see these failures
    HIDDEN = "hidden"  # never shown to the optimizer; used for the honest score


class EvalCase(ForgeModel):
    """One test question with its expected grounding."""

    case_id: str = Field(pattern=r"^E-\d{3,}$")
    question: str = Field(min_length=5)
    category: EvalCategory
    should_refuse: bool
    expected_fact_ids: list[FactId] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    split: EvalSplit = EvalSplit.PRACTICE
    computed: bool = False

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.category == EvalCategory.OUT_OF_SCOPE and not self.should_refuse:
            raise ValueError("An out_of_scope case must have should_refuse=True")
        if self.should_refuse and self.expected_fact_ids:
            raise ValueError("A refusal case cannot expect facts")
        if self.should_refuse and self.key_points:
            raise ValueError("A refusal case cannot have key points")
        if not self.should_refuse and not self.expected_fact_ids:
            raise ValueError("An answerable case needs at least one expected fact")
        if self.category == EvalCategory.MULTI_DOC and len(set(self.expected_sources)) < 2:
            raise ValueError("A multi_doc case needs sources from at least two documents")
        return self


class EvalSet(ForgeModel):
    """All test cases for one agent."""

    cases: list[EvalCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_unique_ids(self) -> Self:
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate eval case ids")
        return self

    @property
    def practice(self) -> list[EvalCase]:
        return [case for case in self.cases if case.split == EvalSplit.PRACTICE]

    @property
    def hidden(self) -> list[EvalCase]:
        return [case for case in self.cases if case.split == EvalSplit.HIDDEN]
