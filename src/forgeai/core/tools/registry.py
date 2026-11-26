"""The tool registry: what exists, what is possible for a folder, and how to build it."""

from collections.abc import Iterable
from pathlib import Path

from forgeai.core.schemas import ToolName
from forgeai.core.tools.base import Tool
from forgeai.core.tools.calculator import CalculatorTool
from forgeai.core.tools.csv_lookup import CsvLookupTool
from forgeai.core.tools.current_date import CurrentDateTool
from forgeai.core.tools.weather import WeatherTool

TOOL_CLASSES: dict[ToolName, type[Tool]] = {
    ToolName.CSV_LOOKUP: CsvLookupTool,
    ToolName.CALCULATOR: CalculatorTool,
    ToolName.WEATHER: WeatherTool,
    ToolName.CURRENT_DATE: CurrentDateTool,
}

# One-line summary of every tool, used by the agent generator to choose tools
TOOL_CATALOG: dict[ToolName, str] = {name: cls.summary for name, cls in TOOL_CLASSES.items()}


def available_tool_names(docs_folder: Path) -> list[ToolName]:
    """Tools that CAN work for this folder (csv_lookup needs at least one CSV file)."""
    has_csv = any(docs_folder.glob("*.csv"))
    return [name for name in ToolName if name != ToolName.CSV_LOOKUP or has_csv]


def build_tools(names: Iterable[ToolName], docs_folder: Path | None = None) -> dict[ToolName, Tool]:
    """Create ready-to-use tool objects for the given names."""
    tools: dict[ToolName, Tool] = {}
    for name in names:
        tool_name = ToolName(name)
        if tool_name == ToolName.CSV_LOOKUP:
            if docs_folder is None:
                raise ValueError("csv_lookup needs a docs_folder")
            tools[tool_name] = CsvLookupTool(docs_folder)
        else:
            tools[tool_name] = TOOL_CLASSES[tool_name]()
    return tools


def describe_tools_for_prompt(tools: Iterable[Tool]) -> str:
    """Compact tool list for an LLM prompt, e.g. 'calculator(expression): ...'.

    Optional arguments end with '?'. Kept short on purpose: every token costs time.
    """
    lines = []
    for tool in tools:
        schema = tool.args_model.model_json_schema()
        required = set(schema.get("required", []))
        arguments = ", ".join(
            name if name in required else f"{name}?" for name in schema.get("properties", {})
        )
        lines.append(f"- {tool.name.value}({arguments}): {tool.description}")
    return "\n".join(lines)
