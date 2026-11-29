"""Compare two agents graded on the same exam, case by case, and write BASELINE.md."""

import json
from pathlib import Path
from typing import Any

GROUPS = ("both pass", "factory only", "human only", "both fail")


def load_results(path: Path) -> list[dict[str, Any]]:
    """Read a saved results.json (a list of case results, or {"results": [...]})."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("results", [])


def compare_outcomes(factory: dict[str, bool], human: dict[str, bool]) -> dict[str, list[str]]:
    """Sort every case into: both pass / factory only / human only / both fail."""
    groups: dict[str, list[str]] = {name: [] for name in GROUPS}
    for case_id in sorted(set(factory) | set(human)):
        by_factory, by_human = factory.get(case_id, False), human.get(case_id, False)
        if by_factory and by_human:
            groups["both pass"].append(case_id)
        elif by_factory:
            groups["factory only"].append(case_id)
        elif by_human:
            groups["human only"].append(case_id)
        else:
            groups["both fail"].append(case_id)
    return groups


def _pct(value: Any) -> str:
    return f"{value:.0%}" if isinstance(value, (int, float)) else "n/a"


def render_baseline_report(
    *,
    factory_card: dict[str, Any],
    human_card: dict[str, Any],
    groups: dict[str, list[str]],
    questions: dict[str, str],
    reasons: dict[str, dict[str, list[str]]],
) -> str:
    lines = [
        "# Factory vs human baseline",
        "",
        (
            "Same exam, same judge model and same judge calibration; "
            "only the agent definition differs."
        ),
        "",
        "| | Factory | Human |",
        "|---|---|---|",
    ]
    for label, key in [
        ("Overall", "score"),
        ("Practice", "practice_score"),
        ("Hidden", "hidden_score"),
    ]:
        lines.append(f"| {label} | {_pct(factory_card.get(key))} | {_pct(human_card.get(key))} |")
    lines.append(
        f"| Cases passed | {factory_card.get('passed')}/{factory_card.get('total')} "
        f"| {human_card.get('passed')}/{human_card.get('total')} |"
    )
    lines += ["", "## Case by case", ""]
    lines += [f"- **{name}**: {len(ids)}" for name, ids in groups.items()]

    sections = [
        ("factory only", "Where the factory beats the human", "human"),
        ("human only", "Where the human beats the factory", "factory"),
    ]
    for group, title, loser in sections:
        if groups[group]:
            lines += ["", f"## {title}", ""]
            for case_id in groups[group]:
                why = "; ".join(reasons.get(loser, {}).get(case_id, [])) or "no reason recorded"
                lines.append(f"- `{case_id}` {questions.get(case_id, '')}")
                lines.append(f"  - {loser} failed: {why}")
    if groups["both fail"]:
        lines += ["", "## Hard for both", ""]
        lines += [f"- `{case_id}` {questions.get(case_id, '')}" for case_id in groups["both fail"]]
    return "\n".join(lines) + "\n"
