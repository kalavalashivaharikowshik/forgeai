"""Small UI helpers without heavy dependencies (pandas can be blocked on locked-down PCs)."""

import html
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


TONES = ("good", "bad", "warn", "info", "neutral")


def esc(value: Any) -> str:
    """Escape text for HTML (answers may contain '<'), keeping line breaks."""
    return html.escape(str(value), quote=True).replace("\n", "<br>")


def badge(text: Any, tone: str = "neutral") -> str:
    tone = tone if tone in TONES else "neutral"
    return f'<span class="fa-badge fa-{tone}">{esc(text)}</span>'


def chips(items: list[Any], tone: str = "neutral") -> str:
    return "".join(badge(item, tone) for item in items) or '<span class="fa-muted">none</span>'


def ring(fraction: Any, label: str, *, small: bool = False) -> str:
    """A circular score: green >= 90%, amber >= 70%, red below."""
    value = max(0.0, min(1.0, fraction)) if isinstance(fraction, (int, float)) else None
    shown = pct(value) if value is not None else "—"
    filled = value or 0.0
    color = "#1D9E75" if filled >= 0.9 else "#BA7517" if filled >= 0.7 else "#E24B4A"
    size = " fa-ring-sm" if small else ""
    return (
        f'<div class="fa-ring{size}" style="background:conic-gradient({color} '
        f'{round(filled * 360)}deg,#E5E7EB 0)"><div class="fa-ring-in"><b>{shown}</b>'
        f"<span>{esc(label)}</span></div></div>"
    )


def metric(label: str, value: Any, fraction: Any = None) -> str:
    bar = ""
    if isinstance(fraction, (int, float)):
        width = round(max(0.0, min(1.0, fraction)) * 100)
        bar = f'<div class="fa-bar"><div style="width:{width}%"></div></div>'
    return (
        f'<div class="fa-metric"><div class="fa-label">{esc(label)}</div>'
        f'<div class="fa-value">{esc(value)}</div>{bar}</div>'
    )


def grid(items: list[str]) -> str:
    return '<div class="fa-grid">' + "".join(items) + "</div>"


def card(inner: str) -> str:
    return f'<div class="fa-card">{inner}</div>'


def timeline(steps: list[tuple[str, str]]) -> str:
    """steps: (tone, inner_html); tone colours the dot (good / bad / neutral)."""
    body = "".join(
        f'<div class="fa-step"><span class="fa-dot fa-dot-{tone}"></span>{inner}</div>'
        for tone, inner in steps
    )
    return f'<div class="fa-tl">{body}</div>'


def stepper(rows: list[dict[str, str]]) -> str:
    """A horizontal step tracker.

    Symbols: ✓ done, … running, ✕ failed, n pending.
    """
    parts = []
    for number, row in enumerate(rows, start=1):
        state = row.get("state", "")
        kind = next((k for k in ("done", "running", "failed") if k in state), "pending")
        symbol = {"done": "✓", "running": "…", "failed": "✕"}.get(kind, str(number))
        parts.append(
            f'<div class="fa-st fa-st-{kind}" '
            f'title="{esc(row.get("detail", ""))}">'
            f'<div class="fa-st-dot">{symbol}</div>'
            f'<div class="fa-st-name">{esc(row["stage"])}</div>'
            "</div>"
        )
    return '<div class="fa-steps">' + "".join(parts) + "</div>"
