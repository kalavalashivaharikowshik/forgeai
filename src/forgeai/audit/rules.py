"""Layer 1 of the judge: deterministic rules. Free, fast, unbiased."""

import re
import unicodedata
from dataclasses import dataclass, field

from forgeai.core.schemas import EvalCase
from forgeai.runner import AgentTrace

_NUMBER_RE = re.compile(r"\d+(?:[.:]\d+)?")


def normalize_answer(text: str) -> str:
    """Make equivalent writings identical: 'Rs 1,500' = 'Rs. 1500', '15%' = '15 percent'."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("₹", "rs ").replace("%", " percent").replace("per cent", "percent")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # thousands commas
    return re.sub(r"\s+", " ", text).strip()


def numbers_in(text: str) -> set[str]:
    found = set()
    for number in _NUMBER_RE.findall(normalize_answer(text)):
        found.add(number if (":" in number or "." in number) else (number.lstrip("0") or "0"))
    return found


def missing_numbers(key_points: list[str], answer: str) -> list[str]:
    """Numbers the key points require that the answer does not contain."""
    needed: set[str] = set()
    for point in key_points:
        needed |= numbers_in(point)
    return sorted(needed - numbers_in(answer))


@dataclass
class RuleCheck:
    passed: bool
    final: bool  # True = verdict decided by rules alone; False = also ask the LLM judge
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def rule_check(case: EvalCase, trace: AgentTrace) -> RuleCheck:
    if trace.error:
        return RuleCheck(False, True, {"no_error": False}, [f"agent error: {trace.error[:150]}"])

    if case.should_refuse:
        if trace.refused:
            return RuleCheck(True, True, {"refused_when_required": True})
        return RuleCheck(
            False, True, {"refused_when_required": False}, ["answered a question it must refuse"]
        )

    if trace.refused:
        return RuleCheck(
            False, True, {"answered_when_possible": False}, ["refused an answerable question"]
        )

    reasons: list[str] = []
    if not trace.citations:
        reasons.append("no valid citations")
    if trace.invalid_citations:
        reasons.append(f"cited chunks never shown: {', '.join(trace.invalid_citations)}")
    missing = missing_numbers(case.key_points, trace.answer)
    if missing:
        reasons.append(f"missing or changed numbers: {', '.join(missing)}")

    checks = {
        "valid_citations": bool(trace.citations) and not trace.invalid_citations,
        "numbers_correct": not missing,
    }
    passed = all(checks.values())
    return RuleCheck(passed=passed, final=not passed, checks=checks, reasons=reasons)
