"""CSV lookup: search rows in the CSV files of the document folder."""

import csv
import re
from pathlib import Path

from pydantic import Field

from forgeai.core.schemas import ForgeModel, ToolName
from forgeai.core.tools.base import Tool, ToolError

# "part_no = 'SP-1001'", "part_no == SP-1001", "part_no: SP-1001", "name like '%pump%'"
_FILTER_RE = re.compile(r"^\s*([A-Za-z_][\w ]*?)\s*(?:==|=|:|\blike\b|\bis\b)\s*(.+?)\s*$", re.I)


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

    def _parse_query(self, query: str, column: str | None) -> tuple[str, str | None]:
        """LLMs often write SQL-style filters. Understand 'column = value' when the left side is
        a real column; strip quotes and wildcards. Plain text queries are left unchanged."""
        match = _FILTER_RE.match(query)
        if match:
            left, right = match.group(1).strip(), match.group(2)
            known = {c.lower() for columns, _ in self._tables.values() for c in columns}
            if left.lower() in known and (column is None or column.lower() == left.lower()):
                query, column = right, left
        return query.strip().strip("'\"%").strip(), column

    def _run(self, args: CsvLookupArgs) -> str:
        files = [args.file] if args.file else list(self._tables)
        for file_name in files:
            if file_name not in self._tables:
                raise ToolError(f"Unknown file '{file_name}'. Available: {self._files_summary()}")

        value, column = self._parse_query(args.query, args.column)
        if not value:
            raise ToolError("The query is empty after removing quotes and wildcards.")
        query = value.lower()
        matches: list[str] = []
        column_found = column is None
        for file_name in files:
            columns, rows = self._tables[file_name]
            search_columns = columns
            if column:
                search_columns = [c for c in columns if c.lower() == column.lower()]
                if not search_columns:
                    continue
                column_found = True
            for number, row in enumerate(rows, start=1):  # same "row N" as the fact ledger
                if any(query in (row.get(c) or "").lower() for c in search_columns):
                    values = "; ".join(f"{c}: {row.get(c) or ''}" for c in columns)
                    matches.append(f"{file_name} row {number}: {values}")

        if not column_found:
            raise ToolError(f"Unknown column '{column}'. Available: {self._files_summary()}")
        if not matches:
            where = f" in column '{column}'" if column else ""
            return f"No rows matched '{value}'{where}."
        shown = matches[: args.limit]
        note = (
            f"\n(showing {len(shown)} of {len(matches)} matches)"
            if len(matches) > len(shown)
            else ""
        )
        return "\n".join(shown) + note
