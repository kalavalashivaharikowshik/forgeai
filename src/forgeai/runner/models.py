"""Data shapes for running an agent: what the LLM returns, and the trace we record."""

from typing import Any, Literal

from pydantic import Field

from forgeai.core.schemas import FactId, ForgeModel


# ---------- LLM output ----------
class AgentAnswer(ForgeModel):
    """Reply schema for agents WITHOUT tools (simpler = fewer mistakes)."""

    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    refused: bool = False


class AgentStep(ForgeModel):
    """Reply schema for agents WITH tools: either call one tool, or answer."""

    action: Literal["tool", "answer"]
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    refused: bool = False


# ---------- trace (our evidence for the judge and the optimizer) ----------
class ToolCallRecord(ForgeModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    result: str


class AgentTrace(ForgeModel):
    question: str
    answer: str = ""
    refused: bool = False
    citations: list[str] = Field(default_factory=list)  # verified: were really shown
    invalid_citations: list[str] = Field(default_factory=list)  # cited but never shown
    cited_fact_ids: list[FactId] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_fact_ids: list[FactId] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    over_word_limit: bool = False
    error: str = ""
    tokens: int = 0
    latency_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.error
