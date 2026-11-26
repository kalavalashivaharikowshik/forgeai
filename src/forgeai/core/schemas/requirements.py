"""Requirements produced by the Builder room (intake + groundability guard)."""

from typing import Self

from pydantic import Field, model_validator

from forgeai.core.schemas.base import ForgeModel


class GapFlag(ForgeModel):
    """A topic the requester wants, but the documents cannot support."""

    topic: str = Field(min_length=1)
    reason: str = Field(min_length=5)


class Requirements(ForgeModel):
    """Structured requirements document (assignment requirement 1)."""

    agent_name: str = Field(min_length=1)
    scope: str = Field(min_length=10)
    audience: str = Field(min_length=1)
    tone: str = Field(min_length=1)
    must_answer_topics: list[str] = Field(min_length=1)
    must_refuse_topics: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(
        default_factory=list,
        description="Answers made by the stand-in requester in unattended mode",
    )
    gaps: list[GapFlag] = Field(
        default_factory=list,
        description="Topics flagged by the groundability guard",
    )

    @model_validator(mode="after")
    def check_no_topic_in_both_lists(self) -> Self:
        answer = {topic.lower() for topic in self.must_answer_topics}
        refuse = {topic.lower() for topic in self.must_refuse_topics}
        overlap = sorted(answer & refuse)
        if overlap:
            raise ValueError(f"Topics cannot be in both must-answer and must-refuse: {overlap}")
        return self

    @property
    def is_fully_groundable(self) -> bool:
        """True when the guard found no unsupported topics."""
        return not self.gaps
