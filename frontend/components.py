"""Small UI helpers without heavy dependencies (pandas can be blocked on locked-down PCs)."""

from typing import Any


def markdown_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render rows as a Markdown table. Pipes and newlines in cells are escaped."""
    if not rows:
        return "_(none)_"
    columns = columns or list(rows[0])

    def cell(value: Any) -> str:
        return str("" if value is None else value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join([header, separator, *body])
