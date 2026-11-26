"""Current date tool."""

from collections.abc import Callable
from datetime import datetime

from forgeai.core.schemas import ForgeModel, ToolName
from forgeai.core.tools.base import Tool


class CurrentDateArgs(ForgeModel):
    """This tool takes no arguments."""


class CurrentDateTool(Tool):
    name = ToolName.CURRENT_DATE
    summary = (
        "Return today's date. Use when an answer depends on today's date "
        "(deadlines, days remaining, upcoming dates)."
    )
    args_model = CurrentDateArgs

    def __init__(self, clock: Callable[[], datetime] = datetime.now) -> None:
        self._clock = clock

    def _run(self, args: CurrentDateArgs) -> str:
        now = self._clock()
        return f"Today is {now:%A}, {now:%Y-%m-%d}."
