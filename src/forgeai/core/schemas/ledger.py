"""Fact ledger models: the single source of truth for every later stage."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from forgeai.core.schemas.base import ForgeModel

FACT_ID_PATTERN = r"^F-\d{3,}$"

# A reusable type: a string that must look like "F-001"
FactId = Annotated[str, Field(pattern=FACT_ID_PATTERN)]


class Fact(ForgeModel):
    """One small, checkable fact taken from a document."""

    fact_id: FactId
    text: str = Field(min_length=3)
    source_doc: str = Field(min_length=1, description="File name, e.g. leave_policy.pdf")
    location: str = Field(default="", description="Page, section or CSV row")
    topic: str = Field(default="", description="Short label, e.g. 'sick leave'")


class FactLedger(ForgeModel):
    """All facts extracted from one document folder."""

    facts: list[Fact] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_unique_ids(self) -> Self:
        ids = [fact.fact_id for fact in self.facts]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"Duplicate fact ids: {duplicates}")
        return self

    def get(self, fact_id: str) -> Fact | None:
        """Find a fact by id, or return None."""
        return next((fact for fact in self.facts if fact.fact_id == fact_id), None)

    @property
    def source_docs(self) -> set[str]:
        """All document names that contributed at least one fact."""
        return {fact.source_doc for fact in self.facts}
