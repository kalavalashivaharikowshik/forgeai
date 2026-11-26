"""Manual check: show the tools available for a folder and try each one.

Usage:
    python -m forgeai.core.tools data/samples/hr_mini
"""

import argparse
import sys
from pathlib import Path

from forgeai.core.schemas import ToolName
from forgeai.core.tools import available_tool_names, build_tools, describe_tools_for_prompt

DEMO_CALLS = {
    ToolName.CALCULATOR: {"expression": "1,500 * 3"},
    ToolName.CURRENT_DATE: {},
    ToolName.CSV_LOOKUP: {"query": "Diwali"},
    ToolName.WEATHER: {"city": "Chennai"},
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Try every available tool on a folder.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    names = available_tool_names(args.folder)
    tools = build_tools(names, docs_folder=args.folder)
    print(f"Available tools for this folder: {', '.join(name.value for name in names)}\n")
    print(describe_tools_for_prompt(tools.values()))
    print()
    for name, tool in tools.items():
        result = tool.invoke(DEMO_CALLS[name])
        print(f"{name.value:<13}-> {result.as_text()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
