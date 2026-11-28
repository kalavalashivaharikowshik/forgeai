"""Small UI helpers without heavy dependencies (pandas can be blocked on locked-down PCs)."""

import json
from typing import Any


def markdown_table(
    rows: list[dict[str, Any]], columns: list[str] | None = None, *, max_chars: int | None = None
) -> str:
    """Render rows as a Markdown table. Pipes/newlines are escaped; nested values become JSON;
    long cells can be shortened with max_chars."""
    if not rows:
        return "_(none)_"
    columns = columns or list(rows[0])

    def cell(value: Any) -> str:
        if isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False)
        else:
            text = str("" if value is None else value)
        text = text.replace("|", "\\|").replace("\n", " ")
        if max_chars and len(text) > max_chars:
            text = text[: max_chars - 1] + "…"
        return text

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


def pct(value: Any) -> str:
    """0.903 -> '90%'; None -> '—'. Scores are stored as fractions."""
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:.0%}" if value <= 1 else f"{value:.0f}%"
