"""build_exam(): plan -> write -> test the tests -> split. BLIND: it never sees the agent."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from forgeai.builder.models import GroundingReport
from forgeai.config import Settings
from forgeai.core.llm import LLMClient
from forgeai.core.retrieval import Embedder, Retriever, retrieved_fact_ids
from forgeai.core.schemas import (
    EvalCase,
    EvalCategory,
    EvalSet,
    FactLedger,
    Requirements,
    RetrievalConfig,
)
from forgeai.exam.calculations import calculation_cases
from forgeai.exam.models import DroppedCase, ExamReport
from forgeai.exam.planner import (
    Candidate,
    assign_splits,
    cover_every_fact,
    eligible_facts,
    fallback_key_points,
    is_leaky,
    normalize,
    pick_facts,
    pick_multi_doc_pairs,
    verified_key_points,
)
from forgeai.exam.writer import verify_answerable, write_out_of_scope, write_questions

OUT_OF_SCOPE_RETRIEVAL = RetrievalConfig(
    chunk_size=50, chunk_overlap=0, top_k=3, search_mode="hybrid"
)


@dataclass(frozen=True)
class ExamPlan:
    """How many candidates to WRITE. We over-generate, because verification drops some."""

    answerable: int = 14
    ambiguous: int = 4
    multi_doc: int = 4
    out_of_scope: int = 6


@dataclass
class ExamResult:
    eval_set: EvalSet
    report: ExamReport


def build_exam(
    requirements: Requirements,
    grounding: GroundingReport,
    ledger: FactLedger,
    *,
    llm: LLMClient,
    embedder: Embedder,
    settings: Settings,
    plan: ExamPlan | None = None,
) -> ExamResult:
    plan = plan or ExamPlan()
    writer = {"llm": llm, "model": settings.factory_model, "max_retries": settings.llm_max_retries}
    checker = {"llm": llm, "model": settings.judge_model, "max_retries": settings.llm_max_retries}

    # 1) plan (code)
    facts = eligible_facts(ledger, grounding)
    answer_facts = pick_facts(facts, plan.answerable)
    vague_facts = pick_facts(facts, plan.ambiguous, exclude={f.fact_id for f in answer_facts})
    pairs = pick_multi_doc_pairs(facts, plan.multi_doc)

    # 2) write (factory model)
    candidates = [
        *write_questions([[f] for f in answer_facts], EvalCategory.ANSWERABLE, **writer),
        *write_questions([[f] for f in vague_facts], EvalCategory.AMBIGUOUS, **writer),
        *write_questions([list(pair) for pair in pairs], EvalCategory.MULTI_DOC, **writer),
    ]
    out_of_scope = write_out_of_scope(requirements, plan.out_of_scope, **writer)
    generated = len(candidates) + len(out_of_scope)

    dropped: list[DroppedCase] = []
    seen: set[str] = set()

    def drop(candidate: Candidate, reason: str) -> None:
        dropped.append(
            DroppedCase(
                category=candidate.category.value, question=candidate.question, reason=reason
            )
        )

    def is_duplicate(candidate: Candidate) -> bool:
        key = normalize(candidate.question)
        if key in seen:
            drop(candidate, "duplicate question")
            return True
        seen.add(key)
        return False

    # 3a) test the tests: deterministic checks
    checked: list[Candidate] = []
    for candidate in candidates:
        if is_duplicate(candidate):
            continue
        points = verified_key_points(candidate.key_points, candidate.facts) or fallback_key_points(
            candidate.facts
        )
        if candidate.category == EvalCategory.MULTI_DOC:
            points = cover_every_fact(points, candidate.facts)
        if not points:
            drop(candidate, "no checkable key points in the facts")
        elif is_leaky(candidate.question, points):
            drop(candidate, "the question gives away the answer")
        else:
            candidate.key_points = points
            checked.append(candidate)

    # 3b) independent verifier: answerable from its own facts alone?
    kept: list[Candidate] = []
    verdicts = verify_answerable([(c.question, c.facts) for c in checked], **checker)
    for number, candidate in enumerate(checked, start=1):
        verdict = verdicts.get(number)
        if verdict is None:
            drop(candidate, "the verifier gave no verdict")
        elif not verdict.answerable:
            drop(candidate, f"verifier: not answerable from its facts ({verdict.reason})")
        else:
            kept.append(candidate)

    # 3c) refusal tests must NOT be answerable from the closest facts in the documents
    retriever = Retriever(ledger, OUT_OF_SCOPE_RETRIEVAL, embedder)
    refusal_candidates = [c for c in out_of_scope if not is_duplicate(c)]
    refusal_items = []
    for candidate in refusal_candidates:
        ids = sorted(retrieved_fact_ids(retriever.search(candidate.question)))
        refusal_items.append(
            (candidate.question, [fact for i in ids if (fact := ledger.get(i)) is not None])
        )
    refusal_verdicts = verify_answerable(refusal_items, **checker)
    for number, candidate in enumerate(refusal_candidates, start=1):
        verdict = refusal_verdicts.get(number)
        if verdict is None:
            drop(candidate, "the verifier gave no verdict")
        elif verdict.answerable:
            drop(candidate, f"verifier: the documents CAN answer it ({verdict.reason})")
        else:
            kept.append(candidate)

    # 4) ids, split, report
    cases = _to_cases(kept)
    computed = calculation_cases(
        requirements.must_answer_topics, ledger, first_number=len(cases) + 1
    )
    cases += computed
    generated += len(computed)  # code-written cases count as generated too
    eval_set = EvalSet(cases=assign_splits(cases, settings.holdout_ratio))
    by_category = dict(Counter(case.category.value for case in eval_set.cases))
    warnings = []
    if len(eval_set.cases) < settings.min_eval_cases:
        warnings.append(
            f"Only {len(eval_set.cases)} valid cases; the assignment asks for at least "
            f"{settings.min_eval_cases}."
        )
    warnings += [
        f"No '{category.value}' cases survived verification."
        for category in EvalCategory
        if by_category.get(category.value, 0) == 0
    ]
    report = ExamReport(
        generated=generated,
        kept=len(eval_set.cases),
        by_category=by_category,
        practice=len(eval_set.practice),
        hidden=len(eval_set.hidden),
        dropped=dropped,
        warnings=warnings,
    )
    return ExamResult(eval_set=eval_set, report=report)


def _to_cases(kept: list[Candidate]) -> list[EvalCase]:
    cases = []
    for number, candidate in enumerate(kept, start=1):
        refusal = candidate.category == EvalCategory.OUT_OF_SCOPE
        cases.append(
            EvalCase(
                case_id=f"E-{number:03d}",
                question=candidate.question,
                category=candidate.category,
                should_refuse=refusal,
                expected_fact_ids=[] if refusal else [f.fact_id for f in candidate.facts],
                expected_sources=(
                    [] if refusal else list(dict.fromkeys(f.source_doc for f in candidate.facts))
                ),
                key_points=[] if refusal else candidate.key_points,
            )
        )
    return cases


def save_exam(result: ExamResult, run_dir: Path) -> None:
    result.eval_set.save(run_dir / "evals.json")
    result.report.save(run_dir / "exam_report.json")
