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


STAGES = ["ledger", "intake", "generate", "exam", "optimize", "ablation", "report"]


def stage_checklist(
    records: list[dict[str, Any]], *, active: bool, failed: bool
) -> list[dict[str, str]]:
    """Turn finished stage records into a checklist: done / running / failed / pending."""
    done = {str(r.get("name") or r.get("stage")): r for r in records}
    order = [name for name in done if name not in STAGES] + STAGES  # e.g. an optional checkpoint
    rows: list[dict[str, str]] = []
    next_marked = False
    for name in dict.fromkeys(order):
        if name in done:
            rows.append(
                {"stage": name, "state": "✅ done", "detail": str(done[name].get("detail", ""))}
            )
        elif not next_marked and (active or failed):
            rows.append(
                {"stage": name, "state": "⏳ running" if active else "❌ failed", "detail": ""}
            )
            next_marked = True
        else:
            rows.append({"stage": name, "state": "⬜ pending", "detail": ""})
    return rows
