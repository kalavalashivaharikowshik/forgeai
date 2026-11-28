"""Runs page: every agent the factory has built, as cards."""

import streamlit as st
from api_client import ApiError
from components import badge, esc, pct, ring, stage_checklist, stepper

STATUS_TONE = {"ok": "good", "failed": "bad", "running": "info"}

client = st.session_state["client"]


def show(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def passport_for(name: str) -> dict:
    try:
        return client.artifact(name, "passport.json")
    except ApiError:
        return {}


def open_page(name: str, page: str) -> None:
    st.session_state["selected_run"] = name
    st.switch_page(page)


st.title("📋 Runs")
st.caption("Every agent the factory has built. Open a report, or chat with a finished agent.")

try:
    runs = client.runs()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

if not runs:
    st.info("No agents yet. Build your first one on the Build page.")
    st.stop()

columns = st.columns(3)
for index, run in enumerate(runs):
    name, status = run["name"], run.get("status", "?")
    passport = passport_for(name) if status == "ok" else {}
    final = passport.get("final") or {}
    failures = len(passport.get("remaining_failures") or [])
    tags = badge(status, STATUS_TONE.get(status, "neutral"))
    if final:
        hidden = final.get("hidden_score")
        tags += badge(f"hidden {pct(hidden)}", "good" if (hidden or 0) >= 0.9 else "warn")
        tags += (
            badge(f"{failures} failures", "warn")
            if failures
            else badge("no failures found", "good")
        )
    with columns[index % 3], st.container(border=True):
        show(
            '<div style="display:flex;gap:14px;align-items:center">'
            + ring(final.get("score"), "overall", small=True)
            + f'<div><div class="fa-title" style="font-size:17px">{esc(name)}</div>'
            + f'<div class="fa-muted">{esc(passport.get("agent_name", ""))}</div>{tags}</div></div>'
        )
        st.caption(f"Started {str(run.get('started_at', ''))[:16].replace('T', ' ')}")
        left, right = st.columns(2)
        if left.button("📊 Report", key=f"report-{name}"):
            open_page(name, "views/report.py")
        if status == "ok" and right.button("💬 Chat", key=f"chat-{name}"):
            open_page(name, "views/chat.py")

st.subheader("How a run went")
name = st.selectbox("Run", [run["name"] for run in runs])
try:
    detail = client.run(name)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

rows = stage_checklist(
    detail.get("stages", []),
    active=bool(detail.get("active")),
    failed=detail.get("status") == "failed",
)
show(stepper(rows))
for row in rows:
    if row["detail"]:
        st.caption(f"**{row['stage']}** · {row['detail']}")
if detail.get("error"):
    st.error(detail["error"])
