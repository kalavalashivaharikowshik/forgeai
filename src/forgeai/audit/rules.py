"""Layer 1 of the judge: deterministic rules. Free, fast, unbiased."""

import re
import unicodedata
from dataclasses import dataclass, field

from forgeai.core.schemas import EvalCase
from forgeai.runner import AgentTrace

_NUMBER_RE = re.compile(r"\d+(?:[.:]\d+)?")

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}  # fmt: skip
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_COMPOUND_RE = re.compile(rf"\b({'|'.join(_TENS)})[- ]({'|'.join(list(_UNITS)[1:10])})\b")
_WORD_RE = re.compile(rf"\b({'|'.join([*_UNITS, *_TENS])})\b")


def _words_to_digits(text: str) -> str:
    """'six hours' -> '6 hours', 'twenty-six weeks' -> '26 weeks'."""
    text = _COMPOUND_RE.sub(lambda m: str(_TENS[m.group(1)] + _UNITS[m.group(2)]), text)
    return _WORD_RE.sub(lambda m: str({**_UNITS, **_TENS}[m.group(1)]), text)


_ZERO_PHRASES_RE = re.compile(
    r"\b(?:out of stock"
    r"|not (?:currently )?(?:in stock|available)"
    r"|no (?:units? )?(?:in )?stock"
    r"|none (?:in stock|available|left)"
    r"|zero)\b",
    re.IGNORECASE,
)


def _zero_phrases_to_digit(text: str) -> str:
    """People write 0 as words: 'not in stock', 'out of stock', 'zero'. Add an explicit 0
    so the number rule can see it. The original words are kept."""
    return _ZERO_PHRASES_RE.sub(lambda match: f"{match.group(0)} (0)", text)


def normalize_answer(text: str) -> str:
    """Make equivalent writings identical: 'Rs 1,500' = 'Rs. 1500', '15%' = '15 percent'."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("₹", "rs ").replace("%", " percent").replace("per cent", "percent")
    text = _words_to_digits(_zero_phrases_to_digit(text))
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
