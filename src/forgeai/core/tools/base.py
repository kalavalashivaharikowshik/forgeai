"""The base class every tool follows."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from forgeai.core.schemas import ForgeModel, ToolName


class ToolError(Exception):
    """An expected tool failure (bad input, city not found...). Shown to the agent."""


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    output: str = ""
    error: str = ""

    def as_text(self) -> str:
        """What the agent reads back."""
        return self.output if self.ok else f"ERROR: {self.error}"


class Tool(ABC):
    name: ToolName
    summary: str  # one-line description of what the tool does and WHEN to use it
    args_model: type[ForgeModel]

    @property
    def description(self) -> str:
        return self.summary

    def invoke(self, raw_args: dict[str, Any] | None) -> ToolResult:
        """Validate the arguments, run the tool, and never raise."""
        try:
            args = self.args_model.model_validate(raw_args or {})
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or 'args'}: {error['msg']}"
                for error in exc.errors()
            )
            return ToolResult(self.name.value, ok=False, error=f"Invalid arguments: {problems}")

        try:
            return ToolResult(self.name.value, ok=True, output=self._run(args))
        except ToolError as exc:
            return ToolResult(self.name.value, ok=False, error=str(exc))
        except Exception as exc:  # a tool bug must not crash the whole agent
            return ToolResult(self.name.value, ok=False, error=f"Unexpected tool failure: {exc}")

    @abstractmethod
    def _run(self, args: Any) -> str:
        """Do the real work. Raise ToolError for expected problems."""
