"""Layer 2 of the judge (LLM, meaning only) + calibration with planted answers."""

import re
from dataclasses import dataclass

from forgeai.audit.models import Calibration, CanaryResult, JudgeVerdict, JudgeVerdicts
from forgeai.audit.rules import numbers_in
from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt
from forgeai.core.schemas import EvalCase, FactLedger

CANARY_KINDS = ("correct", "verbose_correct", "wrong_number", "invented_claim")
_PADDING_START = "Thank you for your question, I am happy to help with this. "
_PADDING_END = " I hope this clarifies things; please let me know if you have any other questions."
_INVENTED = (
    " In addition, this rule was extended to all contractors in 2019 "
    "and doubles after five years of service."
)


@dataclass(frozen=True)
class JudgeItem:
    question: str
    facts: list[str]
    key_points: list[str]
    answer: str
    context: tuple[str, ...] = ()  # other facts the agent was shown AND cited


def _item_block(number: int, item: JudgeItem) -> str:
    facts = "\n".join(f"- {fact}" for fact in item.facts) or "- (none)"
    points = "\n".join(f"{i}. {point}" for i, point in enumerate(item.key_points, start=1))
    block = (
        f"ITEM {number}\nQUESTION: {item.question}\nREFERENCE FACTS:\n{facts}\n"
        f"KEY POINTS:\n{points or '(none)'}\n"
    )
    if item.context:
        block += "CITED CONTEXT:\n" + "\n".join(f"- {fact}" for fact in item.context) + "\n"
    return block + f"ANSWER: {item.answer}"


def judge_items(
    items: list[JudgeItem],
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
    batch_size: int = 8,
) -> list[JudgeVerdict | None]:
    """Grade items in batches. A verdict with the wrong number of key points counts as None."""
    results: list[JudgeVerdict | None] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        verdicts = generate_structured(
            llm,
            system=load_prompt("judge_answers"),
            user="\n\n".join(_item_block(n, item) for n, item in enumerate(batch, start=1)),
            schema=JudgeVerdicts,
            model=model,
            max_retries=max_retries,
        )
        by_item = {verdict.item: verdict for verdict in verdicts.items}
        for number, item in enumerate(batch, start=1):
            verdict = by_item.get(number)
            ok = verdict is not None and len(verdict.key_points_met) == len(item.key_points)
            results.append(verdict if ok else None)
    return results


def judge_passes(verdict: JudgeVerdict) -> bool:
    return all(verdict.key_points_met) and not verdict.unsupported_claim


def build_canaries(
    cases: list[EvalCase], ledger: FactLedger, limit: int = 3
) -> list[tuple[str, JudgeItem, bool]]:
    """Planted answers with KNOWN verdicts, built from real exam cases that contain numbers."""
    chosen = [
        case
        for case in cases
        if not case.should_refuse and any(numbers_in(point) for point in case.key_points)
    ][:limit]
    canaries: list[tuple[str, JudgeItem, bool]] = []
    for case in chosen:
        facts = [fact.text for fid in case.expected_fact_ids if (fact := ledger.get(fid))]
        base = " ".join(facts)
        wrong = re.sub(r"\d+", lambda match: str(int(match.group(0)) * 2 + 1), base)
        planted = (
            ("correct", base, True),
            ("verbose_correct", _PADDING_START + base + _PADDING_END, True),
            ("wrong_number", wrong, False),
            ("invented_claim", base + _INVENTED, False),
        )
        for kind, answer, expected in planted:
            canaries.append(
                (kind, JudgeItem(case.question, facts, case.key_points, answer), expected)
            )
    return canaries


def calibrate(
    cases: list[EvalCase],
    ledger: FactLedger,
    *,
    llm: LLMClient,
    model: str,
    threshold: float,
    max_retries: int = 2,
) -> Calibration:
    """How often does the LLM judge agree with answers whose verdict we already know?"""
    canaries = build_canaries(cases, ledger)
    if not canaries:
        return Calibration(agreement=0.0, trusted=False)
    verdicts = judge_items(
        [item for _kind, item, _expected in canaries], llm=llm, model=model, max_retries=max_retries
    )
    results = [
        CanaryResult(
            kind=kind,
            question=item.question,
            expected_pass=expected,
            judged_pass=None if verdict is None else judge_passes(verdict),
        )
        for (kind, item, expected), verdict in zip(canaries, verdicts, strict=True)
    ]
    agreement = sum(r.judged_pass == r.expected_pass for r in results) / len(results)
    return Calibration(
        canaries=results, agreement=round(agreement, 3), trusted=agreement >= threshold
    )
