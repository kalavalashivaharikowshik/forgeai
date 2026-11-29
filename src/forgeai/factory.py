"""The whole factory in one call: brief + documents -> tested agent + honest report.

Every stage is timed, its token use recorded, and the result written to run.json,
so a failed or slow run can always be explained afterwards.
"""

import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import Field

from forgeai.audit import save_evaluation
from forgeai.builder import (
    GroundabilityError,
    Requester,
    StandInRequester,
    check_groundability,
    find_uncovered_documents,
    run_intake,
    save_intake,
)
from forgeai.builder.generator import generate_agent, save_generation
from forgeai.builder.models import GroundingReport
from forgeai.config import Settings
from forgeai.core.llm import LLMClient
from forgeai.core.retrieval import Embedder
from forgeai.core.schemas import FactLedger, ForgeModel, GapFlag, Requirements
from forgeai.exam import build_exam, save_exam
from forgeai.ledger import build_ledger_from_folder
from forgeai.optimizer import ablate_tools, make_evaluator, optimize
from forgeai.passport import build_passport, render_report

T = TypeVar("T")
Checkpoint = Callable[[Requirements], Requirements]


class FactoryError(RuntimeError):
    """A stage failed. The message names the stage; run.json has the details."""


class StageRecord(ForgeModel):
    name: str
    seconds: float
    tokens: int
    detail: str = ""


class RunManifest(ForgeModel):
    brief: str
    docs_folder: str
    run_dir: str
    started_at: str
    finished_at: str = ""
    status: Literal["running", "ok", "failed"] = "running"
    error: str = ""
    settings: dict[str, Any] = Field(default_factory=dict)
    stages: list[StageRecord] = Field(default_factory=list)
    headline: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _settings_snapshot(settings: Settings) -> dict[str, Any]:
    return {
        "provider": settings.llm_provider,
        "factory_model": settings.factory_model,
        "agent_model": settings.agent_model,
        "judge_model": settings.judge_model,
        "max_iterations": settings.max_iterations,
        "holdout_ratio": settings.holdout_ratio,
        "cache_enabled": settings.llm_cache_enabled,
    }


class StageRunner:
    """Runs one stage: logs it, times it, counts its tokens, saves run.json."""

    def __init__(
        self, manifest: RunManifest, run_dir: Path, llm: LLMClient, say: Callable[[str], None]
    ) -> None:
        self.manifest = manifest
        self._run_dir = run_dir
        self._llm = llm
        self._say = say

    def run(self, name: str, step: Callable[[], tuple[T, str]]) -> T:
        self._say(f"[{name}] running...")
        start, tokens_before = time.perf_counter(), self._llm.usage.total_tokens
        try:
            result, detail = step()
        except Exception as exc:
            self.manifest.status = "failed"
            self.manifest.error = f"{name}: {exc}"
            self.manifest.finished_at = _now()
            self.save()
            raise FactoryError(f"Stage '{name}' failed: {exc}") from exc
        record = StageRecord(
            name=name,
            seconds=round(time.perf_counter() - start, 1),
            tokens=self._llm.usage.total_tokens - tokens_before,
            detail=detail,
        )
        self.manifest.stages.append(record)
        self.save()
        self._say(f"[{name}] done in {record.seconds}s, {record.tokens} tokens: {detail}")
        return result

    def save(self) -> None:
        self.manifest.save(self._run_dir / "run.json")


def prepare_run_dir(run_dir: Path, overwrite: bool) -> None:
    """Never silently mix a new run with an old one."""
    if run_dir.exists() and any(run_dir.iterdir()):
        if not overwrite:
            raise FactoryError(f"{run_dir} is not empty. Use --overwrite to replace it.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)


def console_checkpoint(
    input_fn: Callable[[str], str] = input, print_fn: Callable[[str], None] = print
) -> Checkpoint:
    """Stretch goal: the requester approves or edits the requirements before generation."""

    def check(requirements: Requirements) -> Requirements:
        print_fn("\n=== Human checkpoint: review the requirements ===")
        print_fn(f"scope:       {requirements.scope}")
        print_fn(f"must answer: {', '.join(requirements.must_answer_topics)}")
        print_fn(f"must refuse: {', '.join(requirements.must_refuse_topics) or '-'}")
        print_fn(f"gaps:        {', '.join(g.topic for g in requirements.gaps) or '-'}")
        if input_fn("Approve? [Enter = yes, e = edit topics] ").strip().lower() not in {
            "e",
            "edit",
        }:
            return requirements
        answer = input_fn("Must answer (comma-separated, Enter = keep): ").strip()
        refuse = input_fn("Must refuse (comma-separated, Enter = keep): ").strip()
        data = requirements.model_dump()
        if answer:
            data["must_answer_topics"] = [t.strip() for t in answer.split(",") if t.strip()]
        if refuse:
            data["must_refuse_topics"] = [t.strip() for t in refuse.split(",") if t.strip()]
        data["assumptions"] = [
            *requirements.assumptions,
            "Human checkpoint: the requester edited the topics.",
        ]
        return Requirements.model_validate(data)

    return check


def reground(
    requirements: Requirements,
    ledger: FactLedger,
    *,
    llm: LLMClient,
    embedder: Embedder,
    settings: Settings,
) -> tuple[Requirements, GroundingReport]:
    """Re-run the groundability guard on human-edited topics.

    Humans cannot add ungroundable topics.
    """
    report = check_groundability(
        requirements.must_answer_topics,
        ledger,
        llm=llm,
        embedder=embedder,
        model=settings.factory_model,
        max_retries=settings.llm_max_retries,
    )
    report.uncovered_documents = find_uncovered_documents(report, ledger)
    unsupported = report.unsupported_topics
    names = {topic.topic.lower() for topic in unsupported}
    must_answer = [t for t in requirements.must_answer_topics if t.lower() not in names]
    if not must_answer:
        raise GroundabilityError("The documents cannot support any of the edited topics.")
    answer_names = {t.lower() for t in must_answer}
    must_refuse = [
        t
        for t in dict.fromkeys([*requirements.must_refuse_topics, *(u.topic for u in unsupported)])
        if t.lower() not in answer_names
    ]
    known = {gap.topic.lower() for gap in requirements.gaps}
    gaps = [*requirements.gaps] + [
        GapFlag(topic=u.topic, reason=u.reason) for u in unsupported if u.topic.lower() not in known
    ]
    data = requirements.model_dump()
    data.update(
        must_answer_topics=must_answer,
        must_refuse_topics=must_refuse,
        gaps=[gap.model_dump() for gap in gaps],
    )
    return Requirements.model_validate(data), report


def run_factory(
    brief: str,
    docs_folder: Path,
    run_dir: Path,
    *,
    settings: Settings,
    llm: LLMClient,
    embedder: Embedder,
    requester: Requester | None = None,
    checkpoint: Checkpoint | None = None,
    token_budget: int | None = None,
    time_budget_s: float | None = None,
    say: Callable[[str], None] = print,
) -> RunManifest:
    requester = requester or StandInRequester()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "brief.txt").write_text(brief.strip() + "\n", encoding="utf-8")
    manifest = RunManifest(
        brief=brief.strip(),
        docs_folder=str(docs_folder),
        run_dir=str(run_dir),
        started_at=_now(),
        settings=_settings_snapshot(settings),
    )
    stages = StageRunner(manifest, run_dir, llm, say)

    def ledger_stage():
        ledger, loaded = build_ledger_from_folder(docs_folder)
        if not ledger.facts:
            raise FactoryError("no readable facts in the document folder")
        detail = (
            f"{len(ledger.facts)} facts from {len(loaded.documents)} documents "
            f"({len(loaded.skipped)} skipped)"
        )
        return ledger, detail

    ledger = stages.run("ledger", ledger_stage)

    def intake_stage():
        result = run_intake(
            brief, ledger, llm=llm, embedder=embedder, requester=requester, settings=settings
        )
        save_intake(result, run_dir)
        req = result.requirements
        detail = (
            f"{len(result.transcript)} questions, {len(req.must_answer_topics)} topics, "
            f"{len(req.gaps)} gaps"
        )
        return result, detail

    intake = stages.run("intake", intake_stage)
    requirements, grounding = intake.requirements, intake.grounding

    if checkpoint is not None:

        def checkpoint_stage():
            reviewed = checkpoint(requirements)
            unchanged = (
                reviewed.must_answer_topics == requirements.must_answer_topics
                and reviewed.must_refuse_topics == requirements.must_refuse_topics
            )
            if unchanged:
                return (reviewed, grounding), "approved without changes"
            updated, report = reground(
                reviewed, ledger, llm=llm, embedder=embedder, settings=settings
            )
            updated.save(run_dir / "requirements.json")
            report.save(run_dir / "grounding.json")
            return (
                updated,
                report,
            ), f"edited by the requester; {len(updated.gaps)} gaps after re-check"

        requirements, grounding = stages.run("checkpoint", checkpoint_stage)

    def generate_stage():
        result = generate_agent(
            requirements, grounding, ledger, docs_folder, llm=llm, settings=settings
        )
        save_generation(result, run_dir)
        tools = ", ".join(t.value for t in result.genome.tool_names) or "no tools"
        return result.genome, f"agent v0 with {tools}"

    genome = stages.run("generate", generate_stage)

    def exam_stage():
        result = build_exam(
            requirements, grounding, ledger, llm=llm, embedder=embedder, settings=settings
        )
        save_exam(result, run_dir)
        report = result.report
        detail = (
            f"{report.kept} of {report.generated} cases kept "
            f"({report.practice} practice, {report.hidden} hidden)"
        )
        return result.eval_set, detail

    eval_set = stages.run("exam", exam_stage)

    evaluate = make_evaluator(ledger, docs_folder, llm=llm, embedder=embedder, settings=settings)

    def optimize_stage():
        result = optimize(
            genome,
            eval_set,
            requirements,
            evaluate=evaluate,
            llm=llm,
            settings=settings,
            run_dir=run_dir,
            progress=say,
            token_budget=token_budget,
            time_budget_s=time_budget_s,
        )
        log = result.log
        detail = (
            f"final v{log.final_version}, overall {_pct(log.baseline.score)} -> "
            f"{_pct(log.final.score)} ({log.stop_reason})"
        )
        return result, detail

    optimization = stages.run("optimize", optimize_stage)

    def ablation_stage():
        log = optimization.log
        version = (
            max(
                [it.candidate_version for it in log.iterations],
                default=optimization.best.version,
            )
            + 1
        )

        shipped, report, evaluation = ablate_tools(
            optimization.best,
            eval_set,
            optimization.final,
            evaluate=evaluate,
            version=version,
        )

        report.save(run_dir / "ablation.json")

        if evaluation is not None:
            shipped.save(run_dir / f"agent_v{shipped.version}.json")
            shipped.save(run_dir / "agent_final.json")
            save_evaluation(evaluation, run_dir, name="eval_final")

        if not report.results:
            return report, "no tools to test"

        kept = ", ".join(r.tool for r in report.results if r.kept) or "none"
        removed = ", ".join(r.tool for r in report.results if not r.kept) or "none"
        return report, f"kept: {kept}; removed: {removed} ({report.note})"

    stages.run("ablation", ablation_stage)

    def report_stage():
        passport = build_passport(run_dir, docs_folder)
        passport.save(run_dir / "passport.json")
        (run_dir / "REPORT.md").write_text(render_report(passport), encoding="utf-8")
        return passport, "passport.json and REPORT.md written"

    passport = stages.run("report", report_stage)

    manifest.status = "ok"
    manifest.headline = passport.headline
    manifest.finished_at = _now()
    stages.save()
    return manifest
