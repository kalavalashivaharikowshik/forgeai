"""Build the passport deterministically from the run artifacts (no LLM involved)."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from forgeai.audit import Calibration, ResultLog, Scorecard, TraceLog
from forgeai.builder.generator import GenerationReport
from forgeai.builder.models import GroundingReport
from forgeai.config import get_settings
from forgeai.core.schemas import AgentGenome, EvalSet, ForgeModel, Requirements
from forgeai.exam import ExamReport
from forgeai.ledger import build_ledger_from_folder
from forgeai.optimizer import AblationReport, OptimizationLog, diagnose
from forgeai.passport.models import Passport, RemainingFailure, VersionScore

UNDER_TESTED_MIN_FACT_SHARE = 0.2  # ignore small documents
UNDER_TESTED_RATIO = 0.6  # flag if exam share < 60% of fact share
PERFECT_SCORE_NOTE = (
    "A perfect score on a small auto-generated exam most likely means the exam is easy for these "
    "documents, not that the agent is flawless; treat it as 'no failures found', not as proof."
)
TUNED_RULES_NOTE = (
    "Some deterministic grading rules (number words like 'six', and phrases like 'out of stock' "
    "meaning 0) were added after demo failures; they are generic, but were tuned on these demos."
)


def perfect_score_note(passed: int | None, total: int | None) -> str | None:
    return PERFECT_SCORE_NOTE if total and passed == total else None


def under_tested_documents(
    fact_counts: Counter[str], exam_counts: Counter[str]
) -> list[tuple[str, float, float]]:
    """Documents that hold many facts but get well under their fair share of exam questions.

    Returns (document, fact_share, exam_share) for every flagged document.
    """
    total_facts = sum(fact_counts.values())
    total_sources = sum(exam_counts.values())
    if not total_facts:
        return []
    flagged: list[tuple[str, float, float]] = []
    for doc, count in sorted(fact_counts.items()):
        fact_share = count / total_facts
        exam_share = exam_counts.get(doc, 0) / total_sources if total_sources else 0.0
        if (
            fact_share > UNDER_TESTED_MIN_FACT_SHARE
            and exam_share < UNDER_TESTED_RATIO * fact_share
        ):
            flagged.append((doc, fact_share, exam_share))
    return flagged


T = TypeVar("T", bound=ForgeModel)

STATIC_LIMITATIONS = [
    (
        "Facts are extracted by rule-based sentence splitting; "
        "PDF headings are detected heuristically."
    ),
    "Citations are chunk-level, so 'cited facts' can include facts the answer did not use.",
    "Numbers are checked exactly: a date written differently (2026-01-26 vs 26 January) "
    "may be marked wrong.",
    "Multi-document test questions are sometimes two questions joined with 'and'.",
    "The leak check only catches questions that contain their whole answer, not partial leaks.",
    "Test cases, the agent and the judge all use LLMs; scores are estimates, not guarantees.",
]


def _load_optional(model: type[T], path: Path) -> T | None:
    return model.load(path) if path.exists() else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _headline(name: str, version: int, final: Scorecard, failures: list[RemainingFailure]) -> str:
    text = (
        f"{name} v{version} passes {final.passed}/{final.total} exam cases ({_pct(final.score)}); "
        f"hidden (never seen by the optimizer): {_pct(final.hidden_score)}."
    )
    if failures:
        counts = Counter(failure.diagnosis for failure in failures)
        detail = ", ".join(f"{category}: {count}" for category, count in counts.most_common())
        text += f" It still fails {len(failures)} cases ({detail})."
    return text


def build_passport(run_dir: Path, docs_folder: Path) -> Passport:
    requirements = Requirements.load(run_dir / "requirements.json")
    grounding = GroundingReport.load(run_dir / "grounding.json")
    eval_set = EvalSet.load(run_dir / "evals.json")
    ledger, _ = build_ledger_from_folder(docs_folder)
    generation = _load_optional(GenerationReport, run_dir / "generation_report.json")
    exam = _load_optional(ExamReport, run_dir / "exam_report.json")
    log = _load_optional(OptimizationLog, run_dir / "iteration_log.json")

    agent_file = run_dir / "agent_final.json"
    genome = AgentGenome.load(agent_file if agent_file.exists() else run_dir / "agent_v0.json")
    changed = log is not None and log.final_version != log.baseline.agent_version
    ablation = _load_optional(AblationReport, run_dir / "ablation.json")
    final_dir = run_dir / ("eval_final" if (run_dir / "eval_final").exists() else "eval_v0")
    final = Scorecard.load(final_dir / "scorecard.json")
    calibration = Calibration.load(final_dir / "calibration.json")
    traces = TraceLog.load(final_dir / "traces.json").traces
    results = ResultLog.load(final_dir / "results.json").results
    baseline = log.baseline if log else final

    # ---- scores per version ----
    scores = [
        VersionScore(
            version=baseline.agent_version,
            label="baseline (full exam)",
            practice=baseline.practice_score,
            hidden=baseline.hidden_score,
            overall=baseline.score,
            cases=baseline.total,
        )
    ]
    for it in log.iterations if log else []:
        decision = "accepted" if it.accepted else "rolled back"
        target = it.patch.target if it.patch else "-"
        scores.append(
            VersionScore(
                version=it.candidate_version,
                label=f"iteration {it.iteration}: {target} ({decision}, practice only)",
                practice=it.practice_after,
                cases=len(eval_set.practice),
            )
        )
    if changed and log is not None:
        scores.append(
            VersionScore(
                version=log.final.agent_version,
                label="after optimizer (full exam)",
                practice=log.final.practice_score,
                hidden=log.final.hidden_score,
                overall=log.final.score,
                cases=log.final.total,
            )
        )

    if ablation and ablation.reevaluated and not ablation.reverted:
        scores.append(
            VersionScore(
                version=final.agent_version,
                label="after tool ablation (full exam)",
                practice=final.practice_score,
                hidden=final.hidden_score,
                overall=final.score,
                cases=final.total,
            )
        )

    # ---- what still fails, and why ----
    cases = {case.case_id: case for case in eval_set.cases}
    addressed = {
        case_id
        for it in (log.iterations if log else [])
        if it.patch
        for case_id in it.patch.addressed_cases
    }
    failures: list[RemainingFailure] = []
    for result, trace in zip(results, traces, strict=True):
        if result.passed:
            continue
        case = cases[result.case_id]
        diagnosis = diagnose(case, trace, result)
        answer = trace.answer or ("[refused]" if trace.refused else "")
        failures.append(
            RemainingFailure(
                case_id=case.case_id,
                category=case.category.value,
                split=case.split.value,
                diagnosis=diagnosis.category if diagnosis else "unknown",
                evidence=diagnosis.evidence if diagnosis else "; ".join(result.reasons),
                question=case.question,
                key_points=case.key_points,
                answer=answer[:300],
                persisted_after_fix=case.case_id in addressed,
            )
        )

    # ---- limitations and warnings ----
    limitations = list(STATIC_LIMITATIONS)
    if hidden := len(eval_set.hidden):
        limitations.append(
            f"The hidden set has only {hidden} cases, so one case moves the hidden score by "
            f"about {100 / hidden:.0f} points."
        )
    fact_counts = Counter(fact.source_doc for fact in ledger.facts)
    exam_counts = Counter(source for case in eval_set.cases for source in case.expected_sources)
    for doc, fact_share, exam_share in under_tested_documents(fact_counts, exam_counts):
        limitations.append(
            f"{doc} holds {fact_share:.0%} of the facts but only {exam_share:.0%} of the "
            "exam's expected sources, so it is under-tested."
        )
    if note := perfect_score_note(final.passed, final.total):
        limitations.append(note)

    limitations.append(TUNED_RULES_NOTE)
    warnings = list(final.warnings)
    warnings += exam.warnings if exam else []
    warnings += generation.warnings if generation else []
    warnings += log.warnings if log else []
    warnings = list(dict.fromkeys(warnings))

    settings = get_settings()
    return Passport(
        agent_name=genome.name,
        final_version=genome.version,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        headline=_headline(genome.name, genome.version, final, failures),
        models={
            "provider": final.provider or "not recorded",
            "agent": final.agent_model or "not recorded",
            "judge": final.judge_model or "not recorded",
            "factory (current settings)": settings.factory_model,
        },
        documents=sorted(ledger.source_docs),
        fact_count=len(ledger.facts),
        must_answer_topics=requirements.must_answer_topics,
        must_refuse_topics=requirements.must_refuse_topics,
        gaps=requirements.gaps,
        assumptions=requirements.assumptions,
        uncovered_documents=grounding.uncovered_documents,
        tools=[tool.value for tool in genome.tool_names],
        tool_decisions=generation.tool_decisions if generation else [],
        retrieval=genome.retrieval,
        system_prompt=genome.render_system_prompt(),
        exam=exam,
        calibration=calibration,
        baseline=baseline,
        ablation=ablation,
        final=final,
        scores=scores,
        iterations=log.iterations if log else [],
        stop_reason=log.stop_reason if log else "",
        remaining_failures=failures,
        limitations=limitations,
        warnings=warnings,
    )
