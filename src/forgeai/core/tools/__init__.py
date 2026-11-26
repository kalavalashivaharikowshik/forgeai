"""Tools that generated agents may use.

Usage:
    from forgeai.core.tools import build_tools
    tools = build_tools([ToolName.CALCULATOR])
    result = tools[ToolName.CALCULATOR].invoke({"expression": "1500 * 3"})
"""

from forgeai.core.tools.base import Tool, ToolError, ToolResult
from forgeai.core.tools.calculator import CalculatorTool, safe_eval
from forgeai.core.tools.csv_lookup import CsvLookupTool
from forgeai.core.tools.current_date import CurrentDateTool
from forgeai.core.tools.registry import (
    TOOL_CATALOG,
    TOOL_CLASSES,
    available_tool_names,
    build_tools,
    describe_tools_for_prompt,
)
from forgeai.core.tools.weather import WeatherTool

__all__ = [
    "TOOL_CATALOG",
    "TOOL_CLASSES",
    "CalculatorTool",
    "CsvLookupTool",
    "CurrentDateTool",
    "Tool",
    "ToolError",
    "ToolResult",
    "WeatherTool",
    "available_tool_names",
    "build_tools",
    "describe_tools_for_prompt",
    "safe_eval",
]
