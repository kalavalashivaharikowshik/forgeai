"""Report page: an agent's passport, readable in ten seconds."""

import streamlit as st
from api_client import ApiError
from components import markdown_table, pct

KNOWN = {
    "agent_name", "final_version", "generated_at", "headline", "models", "documents",
    "fact_count", "must_answer_topics", "must_refuse_topics", "gaps", "assumptions",
    "uncovered_documents", "tools", "tool_decisions", "retrieval", "system_prompt", "exam",
    "calibration", "baseline", "final", "scores", "iterations", "ablation", "warnings",
    "limitations",
}  # fmt: skip

client = st.session_state["client"]


def bullets(items: list | None) -> None:
    st.markdown("\n".join(f"- {item}" for item in items) if items else "_(none)_")


def show_value(value) -> None:
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        st.markdown(markdown_table(value, max_chars=160))
    elif isinstance(value, list):
        bullets(value)
    elif isinstance(value, dict):
        st.json(value)
    else:
        st.write(value)


st.title("📊 Report")
try:
    runs = client.runs()
except ApiError as exc:
    st.error(str(exc))
    st.stop()
if not runs:
    st.info("No runs yet. Build one on the Build page.")
    st.stop()

name = st.selectbox("Run", [run["name"] for run in runs])
try:
    passport = client.artifact(name, "passport.json")
except ApiError:
    st.info("This run has no report yet. It may still be running.")
    st.stop()

final, baseline = passport.get("final") or {}, passport.get("baseline") or {}
st.subheader(f"{passport.get('agent_name', name)} · v{passport.get('final_version', '?')}")
st.success(passport.get("headline", ""))

delta = None
if isinstance(final.get("score"), (int, float)) and isinstance(baseline.get("score"), (int, float)):
    delta = f"{(final['score'] - baseline['score']) * 100:+.0f} pts vs baseline"
cards = st.columns(5)
cards[0].metric("Overall", pct(final.get("score")), delta=delta)
cards[1].metric(
    "Hidden (honest)", pct(final.get("hidden_score")), help="Never seen by the optimizer"
)
cards[2].metric("Practice", pct(final.get("practice_score")))
cards[3].metric("Cases passed", f"{final.get('passed', '?')}/{final.get('total', '?')}")
cards[4].metric(
    "Judge agreement",
    pct(final.get("judge_agreement")),
    help="Calibration canaries; trusted at 75%+",
)
models = passport.get("models") or {}
fact_count = passport.get("fact_count", "?")
document_count = len(passport.get("documents", []))

st.caption(
    " · ".join(f"{role}: {model}" for role, model in models.items())
    + f" · {fact_count} facts from {document_count} documents"
)

scope, results, tools, exam, warnings, prompt, more, full = st.tabs(
    ["Scope", "Results", "Tools", "Exam", "Warnings", "Agent prompt", "More details", "Full report"]
)

with scope:
    st.markdown("**Answers questions about**")
    bullets(passport.get("must_answer_topics"))
    st.markdown("**Refuses**")
    bullets(passport.get("must_refuse_topics"))
    if passport.get("gaps"):
        st.markdown("**Gaps found by the groundability guard** (the documents don't cover these)")
        st.markdown(markdown_table(passport["gaps"]))
    if passport.get("uncovered_documents"):
        st.warning("Documents no topic uses: " + ", ".join(passport["uncovered_documents"]))
    st.markdown("**Assumptions made during intake**")
    bullets(passport.get("assumptions"))

with results:
    st.markdown("**Score history**")
    st.markdown(
        markdown_table(
            [
                {
                    "version": s.get("version"),
                    "step": s.get("label"),
                    "practice": pct(s.get("practice")),
                    "hidden": pct(s.get("hidden")),
                    "overall": pct(s.get("overall")),
                    "cases": s.get("cases"),
                }
                for s in passport.get("scores", [])
            ]
        )
    )
    for key in [k for k in passport if "fail" in k.lower()]:
        st.markdown(f"**{key.replace('_', ' ').capitalize()}**")
        show_value(passport[key])
    st.markdown("**Improvement iterations** (every change is logged)")
    show_value(passport.get("iterations") or [])

with tools:
    st.markdown("**Final tools:** " + (", ".join(passport.get("tools", [])) or "none"))
    st.markdown("**Generator decisions** (verified by code)")
    show_value(passport.get("tool_decisions") or [])
    ablation = passport.get("ablation")
    st.markdown("**Ablation** (does every tool earn its place?)")
    if isinstance(ablation, dict):
        if ablation.get("note"):
            st.info(ablation["note"])
        rows = [
            {**r, "kept": "✅ kept" if r.get("kept") else "❌ removed"}
            for r in ablation.get("results", [])
        ]
        st.markdown(markdown_table(rows, ["tool", "kept", "reason"]))
    else:
        show_value(ablation)

with exam:
    report = passport.get("exam") or {}
    numbers = st.columns(4)
    for column, key in zip(numbers, ["generated", "kept", "practice", "hidden"], strict=True):
        column.metric(key.capitalize(), report.get(key, "—"))
    by_category = report.get("by_category") or {}
    st.markdown(markdown_table([{"category": k, "cases": v} for k, v in by_category.items()]))
    if report.get("dropped"):
        st.markdown("**Dropped while testing the tests**")
        st.markdown(markdown_table(report["dropped"], max_chars=120))
    bullets(report.get("warnings"))

with warnings:
    st.markdown("**Warnings**")
    bullets((passport.get("warnings") or []) + (final.get("warnings") or []))
    st.markdown("**Known limitations**")
    bullets(passport.get("limitations"))

with prompt:
    st.markdown("**Retrieval settings**")
    show_value(passport.get("retrieval"))
    st.markdown("**System prompt** (assembled by code; the grounding rule is code-owned)")
    st.code(passport.get("system_prompt", ""), language="markdown")

with more:
    others = [key for key in passport if key not in KNOWN and "fail" not in key.lower()]
    if not others:
        st.write("_(nothing else)_")
    for key in others:
        st.markdown(f"**{key}**")
        show_value(passport[key])

with full:
    try:
        st.markdown(client.report(name))
    except ApiError as exc:
        st.info(str(exc))
