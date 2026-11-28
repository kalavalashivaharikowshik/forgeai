"""Report page: an agent's passport as a dashboard."""

import streamlit as st
from api_client import ApiError
from components import badge, card, chips, esc, grid, metric, pct, ring, timeline

DIAGNOSIS_TONE = {
    "retrieval_miss": "bad",
    "hallucination": "bad",
    "agent_error": "bad",
    "prompt_defect": "warn",
    "wrong_refusal": "warn",
}

client = st.session_state["client"]


def show(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def num(value):
    return value if isinstance(value, (int, float)) else None


def short(text, limit: int = 400) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[: limit - 1] + "…"


st.title("📊 Report")
try:
    runs = client.runs()
except ApiError as exc:
    st.error(str(exc))
    st.stop()
if not runs:
    st.info("No runs yet. Build one on the Build page.")
    st.stop()

names = [run["name"] for run in runs]
chosen = st.session_state.get("selected_run")
name = st.selectbox("Run", names, index=names.index(chosen) if chosen in names else 0)
try:
    passport = client.artifact(name, "passport.json")
except ApiError:
    st.info("This run has no report yet. It may still be running.")
    st.stop()

final, baseline = passport.get("final") or {}, passport.get("baseline") or {}
exam = passport.get("exam") or {}
failures = passport.get("remaining_failures") or []
score, base_score = num(final.get("score")), num(baseline.get("score"))
hidden, practice = num(final.get("hidden_score")), num(final.get("practice_score"))

# ---------- hero ----------
tags = [badge(f"Hidden {pct(hidden)}", "good" if (hidden or 0) >= 0.9 else "warn")]
if score is not None and base_score is not None:
    tags.append(badge(f"{(score - base_score) * 100:+.0f} pts vs baseline", "info"))
tags.append(
    badge(f"{len(failures)} failures", "warn") if failures else badge("No failures found", "good")
)
tags.append(
    badge("Judge trusted", "good")
    if final.get("judge_trusted")
    else badge("Judge not trusted", "bad")
)
show(
    '<div class="fa-hero">'
    + ring(score, "overall")
    + "<div>"
    + f'<p class="fa-title">{esc(passport.get("agent_name", name))} '
    + badge(f"v{passport.get('final_version', '?')}")
    + "</p>"
    + f'<p class="fa-sub">{len(passport.get("documents", []))} documents · '
    + f"{esc(passport.get('fact_count', '?'))} facts · "
    + f"{esc(exam.get('kept', final.get('total', '?')))} exam cases</p>"
    + "".join(tags)
    + "</div></div>"
)

total, passed = final.get("total"), final.get("passed")
show(
    grid(
        [
            metric("Hidden (never seen by the optimizer)", pct(hidden), hidden),
            metric("Practice", pct(practice), practice),
            metric(
                "Cases passed",
                f"{passed} / {total}",
                passed / total if isinstance(passed, int) and total else None,
            ),
            metric(
                "Judge agreement",
                pct(num(final.get("judge_agreement"))),
                num(final.get("judge_agreement")),
            ),
        ]
    )
)
if score is not None and score >= 1:
    st.info(
        "No failures found. On a small auto-generated exam this most likely means the exam was "
        "easy for these documents, not that the agent is flawless."
    )

overview, fails, improvements, tools, exam_tab, notes, prompt = st.tabs(
    ["Overview", f"Failures ({len(failures)})", "Improvements", "Tools", "Exam", "Notes", "Prompt"]
)

# ---------- overview ----------
with overview:
    show('<div class="fa-label">Answers questions about</div>')
    show(chips(passport.get("must_answer_topics") or [], "good"))
    show('<div class="fa-label" style="margin-top:12px">Refuses</div>')
    show(chips(passport.get("must_refuse_topics") or [], "bad"))
    gaps = passport.get("gaps") or []
    if gaps:
        show('<div class="fa-label" style="margin-top:12px">Found by the groundability guard</div>')
        for gap in gaps:
            show(
                card(
                    badge("not in the documents", "warn")
                    + f"<b>{esc(gap.get('topic', ''))}</b>"
                    + f'<div class="fa-muted">{esc(gap.get("reason", ""))}</div>'
                )
            )
    if passport.get("uncovered_documents"):
        st.warning("Documents no topic uses: " + ", ".join(passport["uncovered_documents"]))
    if passport.get("assumptions"):
        st.markdown("**Assumptions made during intake**")
        for assumption in passport["assumptions"]:
            st.markdown(f"- {assumption}")
    models = passport.get("models") or {}
    st.caption(" · ".join(f"{role}: {model}" for role, model in models.items()))

# ---------- failures ----------
with fails:
    if not failures:
        st.success("No failures found on this exam.")
    for failure in failures:
        diagnosis = str(failure.get("diagnosis", ""))
        head = badge(diagnosis.replace("_", " "), DIAGNOSIS_TONE.get(diagnosis, "neutral"))
        head += badge(str(failure.get("category", "")).replace("_", " "))
        head += badge(failure.get("split", "")) + badge(failure.get("case_id", ""))
        if failure.get("persisted_after_fix"):
            head += badge("persisted after a fix", "bad")
        expected = " · ".join(failure.get("key_points") or []) or "a polite refusal"
        why = (
            f'<div class="fa-muted" style="margin-top:8px">Why: {esc(failure["evidence"])}</div>'
            if failure.get("evidence")
            else ""
        )
        said = esc(short(failure.get("answer")))
        show(
            card(
                head
                + f'<div class="fa-q">“{esc(failure.get("question", ""))}”</div>'
                + '<div class="fa-cols">'
                + f'<div><div class="fa-label">Expected</div>{esc(expected)}</div>'
                + f'<div><div class="fa-label">Agent said</div>{said}</div>'
                + "</div>"
                + why
            )
        )

# ---------- improvements ----------
with improvements:
    steps: list[tuple[str, str]] = []
    scores = passport.get("scores") or []
    if scores:
        first = scores[0]
        steps.append(
            (
                "neutral",
                f"<b>v{esc(first.get('version', 0))} · baseline</b> "
                + badge(f"practice {pct(num(first.get('practice')))}")
                + badge(f"hidden {pct(num(first.get('hidden')))}"),
            )
        )
    for item in passport.get("iterations") or []:
        patch = item.get("patch") or {}
        accepted = bool(item.get("accepted"))
        change = f"{pct(num(item.get('practice_before')))} → {pct(num(item.get('practice_after')))}"
        inner = (
            f"<b>Iteration {esc(item.get('iteration'))}</b> · "
            f"{esc(str(patch.get('category', '')).replace('_', ' '))} → "
            f"{esc(patch.get('target', ''))} "
            + badge(
                f"{'accepted' if accepted else 'rolled back'} · {change}",
                "good" if accepted else "bad",
            )
            + f'<div class="fa-muted">{esc(patch.get("reason", ""))}</div>'
        )
        if patch.get("before") or patch.get("after"):
            before = esc(short(patch.get("before"), 120))
            after = esc(short(patch.get("after"), 120))
            inner += (
                f'<div class="fa-muted"><span class="fa-code">{before}</span>'
                f' → <span class="fa-code">{after}</span></div>'
            )
        if item.get("fixed_cases"):
            inner += '<div class="fa-muted">fixed: ' + chips(item["fixed_cases"], "good") + "</div>"
        if item.get("broken_cases"):
            inner += '<div class="fa-muted">broke: ' + chips(item["broken_cases"], "bad") + "</div>"
        steps.append(("good" if accepted else "bad", inner))
    if steps:
        show(timeline(steps))
    else:
        st.info("No improvement rounds were needed.")
    if passport.get("stop_reason"):
        st.caption(f"Stopped because: {passport['stop_reason']}")

# ---------- tools ----------
with tools:
    final_tools = set(passport.get("tools") or [])
    decisions = passport.get("tool_decisions") or []
    ablation = passport.get("ablation") if isinstance(passport.get("ablation"), dict) else {}
    verdicts = {row.get("tool"): row for row in ablation.get("results", [])}
    names = list(dict.fromkeys([d.get("tool") for d in decisions] + list(verdicts)))
    cards = []
    for tool in names:
        decision = next((d for d in decisions if d.get("tool") == tool), {})
        if decision and not decision.get("accepted", True):
            verdict = badge("rejected by the generator")
        elif tool in final_tools:
            verdict = badge("kept", "good")
        else:
            verdict = badge("removed", "bad")
        body = f"<b>{esc(tool)}</b> {verdict}"
        if decision:
            body += f'<div class="fa-muted">Generator: {esc(decision.get("reason", ""))}</div>'
        if verdicts.get(tool, {}).get("reason"):
            body += f'<div class="fa-muted">Ablation: {esc(verdicts[tool]["reason"])}</div>'
        cards.append(card(body))
    if cards:
        show(grid(cards))
    else:
        st.info("No tools were proposed for this brief.")
    if ablation.get("note"):
        st.info(ablation["note"])

# ---------- exam ----------
with exam_tab:
    show(
        grid(
            [
                metric(key.capitalize(), exam.get(key, "—"))
                for key in ["generated", "kept", "practice", "hidden"]
            ]
        )
    )
    by_category = exam.get("by_category") or {}
    biggest = max(by_category.values(), default=1) or 1
    show(
        "".join(
            f'<div class="fa-muted">{esc(category.replace("_", " "))} · {count}</div>'
            f'<div class="fa-bar"><div style="width:{round(count / biggest * 100)}%"></div></div>'
            for category, count in by_category.items()
        )
    )
    dropped = exam.get("dropped") or []
    if dropped:
        with st.expander(f"Dropped while testing the tests ({len(dropped)})"):
            for item in dropped:
                st.markdown(
                    f"- **{item.get('category')}**, {item.get('reason')}: _{item.get('question')}_"
                )
    for warning in exam.get("warnings") or []:
        st.warning(warning)

# ---------- notes ----------
with notes:
    for warning in (passport.get("warnings") or []) + (final.get("warnings") or []):
        st.warning(warning)
    st.markdown("**Known limitations**")
    for limitation in passport.get("limitations") or []:
        st.markdown(f"- {limitation}")
    with st.expander("Full report (REPORT.md)"):
        try:
            st.markdown(client.report(name))
        except ApiError as exc:
            st.info(str(exc))
    with st.expander("Raw passport (JSON)"):
        st.json(passport)

# ---------- prompt ----------
with prompt:
    retrieval = passport.get("retrieval") or {}
    show(chips([f"{key}: {value}" for key, value in retrieval.items()], "info"))
    st.code(passport.get("system_prompt", ""), language="markdown")
