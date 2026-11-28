"""Runs page: every agent the factory has built, and how each run went."""

import streamlit as st
from api_client import ApiError
from components import markdown_table

client = st.session_state["client"]

st.title("📋 Runs")
st.caption("Every agent the factory has built. Pick one to see how it was made.")

try:
    runs = client.runs()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

if not runs:
    st.info("No runs yet. Build your first agent on the Build page (coming in F2).")
    st.stop()

st.markdown(
    markdown_table(
        [
            {
                "run": r["name"],
                "status": r["status"],
                "result": r["headline"],
                "started": r["started_at"],
            }
            for r in runs
        ]
    )
)

name = st.selectbox("Open a run", [r["name"] for r in runs])

try:
    detail = client.run(name)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

left, right = st.columns(2)
left.metric("Status", detail["status"])
right.metric("Finished", detail.get("finished_at") or "—")

if detail.get("headline"):
    st.success(detail["headline"])

if detail.get("error"):
    st.error(detail["error"])

st.subheader("Stages")
st.markdown(markdown_table(detail.get("stages", [])))

with st.expander("Full report (REPORT.md)"):
    try:
        st.markdown(client.report(name))
    except ApiError as exc:
        st.info(str(exc))
