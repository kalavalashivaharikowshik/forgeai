"""Safe calculator: arithmetic only, never Python's eval()."""

import ast
import operator
import re

from pydantic import Field

from forgeai.core.schemas import ForgeModel, ToolName
from forgeai.core.tools.base import Tool, ToolError

MAX_EXPONENT = 100

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")  # "1,500" -> "1500"


class CalculatorArgs(ForgeModel):
    expression: str = Field(min_length=1, max_length=200, description="e.g. '1500 * 3'")


def safe_eval(expression: str) -> int | float:
    """Evaluate an arithmetic expression by walking its syntax tree."""
    cleaned = _THOUSANDS_COMMA_RE.sub("", expression)
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Not a valid arithmetic expression: {expression}") from exc
    return _evaluate(tree.body)


def _evaluate(node: ast.AST) -> int | float:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ToolError(f"Exponent too large (max {MAX_EXPONENT})")
        try:
            return _BINARY_OPERATORS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ToolError("Division by zero") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ToolError("Only numbers and + - * / // % ** ( ) are allowed")


def _format_number(value: int | float) -> str:
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(round(value, 6))
    return str(value)


class CalculatorTool(Tool):
    name = ToolName.CALCULATOR
    summary = (
        "Evaluate arithmetic (totals, quantity x price, day counts). "
        "Use when an answer needs math on numbers from the documents."
    )
    args_model = CalculatorArgs

    def _run(self, args: CalculatorArgs) -> str:
        return f"{args.expression} = {_format_number(safe_eval(args.expression))}"
