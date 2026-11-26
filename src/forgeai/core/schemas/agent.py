"""The Agent Genome: a declarative, patchable definition of a generated agent."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from forgeai.core.schemas.base import ForgeModel


class ToolName(StrEnum):
    """The tool registry. Agents may only use tools listed here."""

    CSV_LOOKUP = "csv_lookup"
    CALCULATOR = "calculator"
    WEATHER = "weather"
    CURRENT_DATE = "current_date"


# The fixed order in which prompt blocks are joined into one system prompt
BLOCK_ORDER: tuple[str, ...] = (
    "role",
    "scope",
    "grounding_rule",
    "refusal_rules",
    "tone",
    "output_format",
)


class PromptBlocks(ForgeModel):
    """The system prompt, split into named blocks so we can patch one at a time."""

    role: str = Field(min_length=10)
    scope: str = Field(min_length=10)
    grounding_rule: str = Field(min_length=10)
    refusal_rules: str = Field(min_length=10)
    tone: str = Field(min_length=3)
    output_format: str = Field(min_length=10)


SearchMode = Literal["keyword", "vector", "hybrid"]


class RetrievalConfig(ForgeModel):
    """How documents are chunked and searched. Sizes are counted in WORDS."""

    chunk_size: int = Field(default=150, ge=50, le=1000)
    chunk_overlap: int = Field(default=30, ge=0)
    top_k: int = Field(default=4, ge=1, le=20)
    search_mode: SearchMode = "hybrid"

    @model_validator(mode="after")
    def check_overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ToolSpec(ForgeModel):
    """A tool attached to the agent, with the reason it is needed."""

    name: ToolName
    justification: str = Field(min_length=10)


class OutputContract(ForgeModel):
    """Rules every answer from the generated agent must follow."""

    require_sources: bool = True
    allow_refusal: bool = True
    refusal_message: str = Field(
        default="I can't answer that from my documents.",
        min_length=5,
    )
    max_answer_words: int = Field(default=150, ge=20, le=1000)


class AgentGenome(ForgeModel):
    """The complete, declarative definition of one generated agent."""

    name: str = Field(min_length=1)
    version: int = Field(default=0, ge=0)
    prompt: PromptBlocks
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[ToolSpec] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)

    @model_validator(mode="after")
    def check_unique_tools(self) -> Self:
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("The same tool cannot be attached twice")
        return self

    @property
    def tool_names(self) -> list[ToolName]:
        return [tool.name for tool in self.tools]

    def render_system_prompt(self) -> str:
        """Join all prompt blocks into the final system prompt text."""
        sections = []
        for block in BLOCK_ORDER:
            title = block.replace("_", " ").upper()
            sections.append(f"## {title}\n{getattr(self.prompt, block)}")
        return "\n\n".join(sections)
