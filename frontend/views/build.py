"""Build page: documents + brief -> the factory builds, tests and improves an agent."""

import re

import streamlit as st
from api_client import ApiError
from components import stage_checklist, stepper

RUN_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")
DEMO_FOLDERS = {
    "Ship spares (catalogue CSV + 2 supplier PDFs)": "demos/ship_spares/docs",
    "HR policy (3 policy PDFs)": "demos/hr_policy/docs",
}

client = st.session_state["client"]

st.title("🏗️ Build an agent")
st.caption(
    "Give the factory documents and a one-paragraph brief. It interviews, builds, tests, "
    "improves and reports, unattended. On Groq's free tier a run takes about 15–30 minutes."
)

with st.form("build"):
    source = st.radio("Documents", ["Upload files", "Use a demo folder"], horizontal=True)
    uploads = st.file_uploader(
        "Your documents (used with 'Upload files')",
        type=["pdf", "csv", "md", "txt"],
        accept_multiple_files=True,
    )
    demo = st.selectbox("Demo folder (used with 'Use a demo folder')", list(DEMO_FOLDERS))
    brief = st.text_area(
        "Brief", placeholder="I need an assistant that answers questions about ...", height=120
    )
    name = st.text_input(
        "Run name", placeholder="my_agent", help="lowercase letters, digits, _ or -"
    )
    left, right = st.columns(2)
    iterations = left.select_slider("Max improvement rounds", options=[1, 2, 3], value=3)
    overwrite = right.checkbox("Overwrite an existing run with this name")
    submitted = st.form_submit_button("Build agent", type="primary")

if submitted:
    problems = []
    if not RUN_NAME_RE.match(name):
        problems.append("Run name: start with a letter or digit; use only a-z, 0-9, _ or -.")
    if len(brief.strip()) < 10:
        problems.append("The brief needs at least 10 characters.")
    if source == "Upload files" and not uploads:
        problems.append("Upload at least one document, or choose 'Use a demo folder'.")
    for problem in problems:
        st.error(problem)
    if not problems:
        try:
            if source == "Upload files":
                uploaded = client.upload([(f.name, f.getvalue()) for f in uploads])
                docs_folder = uploaded["docs_folder"]
            else:
                docs_folder = DEMO_FOLDERS[demo]
            client.start_run(
                name, brief.strip(), docs_folder, max_iterations=iterations, overwrite=overwrite
            )
            st.session_state["watch_run"] = name
        except ApiError as exc:
            st.error(str(exc))


@st.fragment(run_every=3)
def show_progress(run_name: str) -> None:
    try:
        detail = client.run(run_name)
    except ApiError:
        st.info(f"Starting {run_name}…")
        return
    active = bool(detail.get("active"))
    failed = detail.get("status") == "failed"
    rows = stage_checklist(detail.get("stages", []), active=active, failed=failed)
    done = sum(row["state"] == "✅ done" for row in rows)
    st.progress(done / len(rows), text=f"{run_name}: {done} of {len(rows)} stages done")
    st.markdown(stepper(rows), unsafe_allow_html=True)
    for row in rows:
        if row["detail"]:
            st.caption(f"**{row['stage']}** · {row['detail']}")
    if failed:
        st.error(detail.get("error") or "The run failed.")
    elif not active and done == len(rows):
        st.success(detail.get("headline") or "Done!")
        st.info("Open the **Runs** page to read the full report.")


if watched := st.session_state.get("watch_run"):
    st.subheader("Progress")
    show_progress(watched)
