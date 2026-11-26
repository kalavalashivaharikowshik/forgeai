"""CSV lookup: search rows in the CSV files of the document folder."""

import csv
from pathlib import Path

from pydantic import Field

from forgeai.core.schemas import ForgeModel, ToolName
from forgeai.core.tools.base import Tool, ToolError


class CsvLookupArgs(ForgeModel):
    query: str = Field(min_length=1, description="Text to search for, e.g. 'fuel pump'")
    column: str | None = Field(default=None, description="Only search this column")
    file: str | None = Field(default=None, description="Only search this CSV file")
    limit: int = Field(default=5, ge=1, le=20)


class CsvLookupTool(Tool):
    name = ToolName.CSV_LOOKUP
    summary = (
        "Look up rows in CSV data files (catalogues, price lists, schedules). "
        "Use when an answer needs exact values from a table."
    )
    args_model = CsvLookupArgs

    def __init__(self, docs_folder: Path) -> None:
        # file name -> (column names, rows)
        self._tables: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
        for path in sorted(docs_folder.glob("*.csv")):
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                rows = list(reader)
                self._tables[path.name] = (list(reader.fieldnames or []), rows)
        if not self._tables:
            raise ValueError(f"No CSV files found in {docs_folder}")

    @property
    def description(self) -> str:
        # Dynamic: tells the LLM which files and columns exist
        return f"{self.summary} Available files: {self._files_summary()}."

    def _files_summary(self) -> str:
        return "; ".join(
            f"{name} (columns: {', '.join(columns)})" for name, (columns, _) in self._tables.items()
        )

    def _run(self, args: CsvLookupArgs) -> str:
        files = [args.file] if args.file else list(self._tables)
        for file_name in files:
            if file_name not in self._tables:
                raise ToolError(f"Unknown file '{file_name}'. Available: {self._files_summary()}")

        query = args.query.lower()
        matches: list[str] = []
        column_found = args.column is None
        for file_name in files:
            columns, rows = self._tables[file_name]
            search_columns = columns
            if args.column:
                search_columns = [c for c in columns if c.lower() == args.column.lower()]
                if not search_columns:
                    continue
                column_found = True
            for number, row in enumerate(rows, start=1):  # same "row N" as the fact ledger
                if any(query in (row.get(column) or "").lower() for column in search_columns):
                    values = "; ".join(f"{column}: {row.get(column) or ''}" for column in columns)
                    matches.append(f"{file_name} row {number}: {values}")

        if not column_found:
            raise ToolError(f"Unknown column '{args.column}'. Available: {self._files_summary()}")
        if not matches:
            return f"No rows matched '{args.query}'."
        shown = matches[: args.limit]
        note = (
            f"\n(showing {len(shown)} of {len(matches)} matches)"
            if len(matches) > len(shown)
            else ""
        )
        return "\n".join(shown) + note
