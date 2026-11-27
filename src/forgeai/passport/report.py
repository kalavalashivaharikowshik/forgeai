"""Render the passport as a human-readable Markdown report."""

from collections import Counter

from forgeai.passport.models import Passport


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render_report(p: Passport) -> str:
    out: list[str] = []
    add = out.append
    base, final = p.baseline, p.final

    add(f"# ForgeAI report: {p.agent_name}\n")
    add(f"_Generated {p.generated_at} by code from the run artifacts. No LLM wrote this report._\n")

    add("## Summary\n")
    add(f"**{p.headline}**\n")
    add(
        f"- Overall: {base.passed}/{base.total} ({_pct(base.score)}) at v{base.agent_version} "
        f"-> {final.passed}/{final.total} ({_pct(final.score)}) at v{p.final_version}"
    )
    add(f"- Practice: {_pct(base.practice_score)} -> {_pct(final.practice_score)}")
    add(
        f"- Hidden (never seen by the optimizer): {_pct(base.hidden_score)} -> "
        f"{_pct(final.hidden_score)}"
    )
    trust = "trusted" if p.calibration.trusted else "NOT trusted"
    add(
        f"- Judge calibration: {_pct(p.calibration.agreement)} agreement "
        f"with planted answers ({trust})"
    )
    add(f"- Optimizer stop reason: {p.stop_reason or 'optimizer not run'}\n")

    add("## Agent\n")
    for role, model in p.models.items():
        add(f"- {role}: `{model}`")
    add(f"- Tools attached: {', '.join(p.tools) or 'none'}")
    for decision in p.tool_decisions:
        verdict = "accepted" if decision.accepted else "rejected"
        add(f"  - {verdict}: `{decision.tool}` for '{decision.topic}' - {decision.reason}")
    r = p.retrieval
    add(
        f"- Retrieval: chunk_size={r.chunk_size}, overlap={r.chunk_overlap}, "
        f"top_k={r.top_k}, mode={r.search_mode}"
    )
    add(f"- Documents: {', '.join(p.documents)} ({p.fact_count} facts)\n")
    add("<details><summary>Final system prompt</summary>\n\n```text")
    add(p.system_prompt)
    add("```\n</details>\n")

    add("## Requirements and coverage\n")
    add(f"- Must answer: {', '.join(p.must_answer_topics)}")
    add(f"- Must refuse: {', '.join(p.must_refuse_topics) or '-'}")
    for gap in p.gaps:
        add(
            f"- GAP (documents cannot support it, so the agent refuses): {gap.topic} - {gap.reason}"
        )
    for doc in p.uncovered_documents:
        add(f"- WARNING: {doc} is not used by any must-answer topic")
    if p.assumptions:
        add("- Assumptions made without a human (unattended mode):")
        add("\n".join(f"  - {assumption}" for assumption in p.assumptions))
    add("")

    if p.exam:
        add("## Exam (blind, generated, verified)\n")
        categories = ", ".join(f"{k} {v}" for k, v in p.exam.by_category.items())
        add(f"- Generated {p.exam.generated}, kept {p.exam.kept}, dropped {len(p.exam.dropped)}")
        add(f"- By category: {categories}")
        add(f"- Split: practice {p.exam.practice}, hidden {p.exam.hidden}")
        for dropped in p.exam.dropped:
            add(f"  - dropped [{dropped.category}] {dropped.question} -> {dropped.reason}")
        add("")

    add("## Judge\n")
    add(
        "Two layers: deterministic rules first (refusals, citations, numbers), "
        "then an LLM judge for meaning only."
    )
    add("Bias defences: judge from a different model family than the agent; yes/no per key point")
    add("(no 1-10 scores, so length earns nothing); answers graded alone, never side by side.\n")
    kinds = Counter(c.kind for c in p.calibration.canaries)
    agreed = Counter(c.kind for c in p.calibration.canaries if c.judged_pass == c.expected_pass)
    for kind, total in kinds.items():
        add(f"- {kind}: {agreed[kind]}/{total} planted answers judged correctly")
    add("")

    add("## Scorecard per version\n")
    add("| Version | Step | Practice | Hidden | Overall |")
    add("|---|---|---|---|---|")
    for s in p.scores:
        add(
            f"| v{s.version} | {s.label} | {_pct(s.practice)} | "
            f"{_pct(s.hidden)} | {_pct(s.overall)} |"
        )
    add("")

    add("## Patch log\n")
    if not p.iterations:
        add("No optimizer iterations were run.\n")
    for it in p.iterations:
        decision = "ACCEPTED" if it.accepted else "ROLLED BACK"
        patch = it.patch
        add(f"### Iteration {it.iteration}: {patch.target if patch else '-'} ({decision})\n")
        add(f"- Failures before: {it.failure_counts}")
        if patch:
            add(f"- Why: {patch.reason}")
            add(f"- Addressed cases: {', '.join(patch.addressed_cases) or '-'}")
            add(f"- Before: `{_short(patch.before, 200)}`")
            add(f"- After: `{_short(patch.after, 200)}`")
        add(f"- Practice: {_pct(it.practice_before)} -> {_pct(it.practice_after)}")
        add(
            f"- Fixed: {', '.join(it.fixed_cases) or '-'} | "
            f"Broke: {', '.join(it.broken_cases) or '-'}\n"
        )

    add("## Tool ablation (does every tool earn its place?)\n")
    if p.ablation is None or not p.ablation.results:
        add("No tools were attached, so there was nothing to test.\n")
    else:
        for row in p.ablation.results:
            add(f"- `{row.tool}`: {'KEPT' if row.kept else 'REMOVED'} - {row.reason}")
        if p.ablation.note:
            add(f"- Result: {p.ablation.note}")
        add("")

    add("## What still fails and why\n")
    if not p.remaining_failures:
        add("All exam cases pass. Treat this with suspicion and review the exam quality.\n")
    for f in p.remaining_failures:
        persisted = " - persisted after a targeted fix" if f.persisted_after_fix else ""
        add(f"### {f.case_id} [{f.category}/{f.split}] {f.diagnosis}{persisted}\n")
        add(f"- Question: {f.question}")
        add(f"- Expected key points: {', '.join(f.key_points) or '(must refuse)'}")
        add(f"- Agent answer: {_short(f.answer) or '-'}")
        add(f"- Evidence: {f.evidence}\n")

    add("## Known limitations\n")
    add("\n".join(f"- {limitation}" for limitation in p.limitations))
    if p.warnings:
        add("\n## Warnings\n")
        add("\n".join(f"- {warning}" for warning in p.warnings))

    add("\n## Cost\n")
    add(f"- Final evaluation: agent tokens {final.agent_tokens}, judge tokens {final.judge_tokens}")
    return "\n".join(out) + "\n"
