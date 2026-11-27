"""Classify every failure by EVIDENCE from the trace - no LLM guessing."""

from collections import Counter

from forgeai.audit import CaseResult
from forgeai.core.schemas import EvalCase
from forgeai.optimizer.models import FIXABLE, Diagnosis
from forgeai.runner import AgentTrace


def diagnose(case: EvalCase, trace: AgentTrace, result: CaseResult) -> Diagnosis | None:
    if result.passed:
        return None
    case_id = case.case_id
    if trace.error:
        return Diagnosis(case_id=case_id, category="agent_error", evidence=trace.error[:150])
    if case.should_refuse:
        return Diagnosis(
            case_id=case_id, category="wrong_refusal", evidence="answered a question it must refuse"
        )

    missing = [fid for fid in case.expected_fact_ids if fid not in trace.retrieved_fact_ids]
    if missing:
        return Diagnosis(
            case_id=case_id,
            category="retrieval_miss",
            evidence=f"expected {', '.join(missing)} not retrieved",
        )
    if trace.refused:
        return Diagnosis(
            case_id=case_id,
            category="wrong_refusal",
            evidence="refused although the expected facts were retrieved",
        )
    if trace.invalid_citations or result.checks.get("no_unsupported_claims") is False:
        return Diagnosis(
            case_id=case_id, category="hallucination", evidence="; ".join(result.reasons)
        )
    if result.checks.get("judge_output_valid") is False:
        return Diagnosis(case_id=case_id, category="judge_error", evidence="judge output malformed")
    return Diagnosis(
        case_id=case_id,
        category="prompt_defect",
        evidence="; ".join(result.reasons) or "answer incomplete",
    )


def plan_fixes(diagnoses: list[Diagnosis]) -> list[str]:
    """Fixable categories, most frequent first (ties broken by FIXABLE order)."""
    counts = Counter(d.category for d in diagnoses if d.category in FIXABLE)
    return sorted(counts, key=lambda category: (-counts[category], FIXABLE.index(category)))
