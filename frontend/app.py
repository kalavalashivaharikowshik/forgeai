"""ForgeAI web UI. Run the API first (forge serve), then: streamlit run frontend/app.py"""

import os
from pathlib import Path

import streamlit as st
from api_client import ApiError, ForgeClient
from embedded_api import ensure_api

DEFAULT_API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="ForgeAI", page_icon="🏭", layout="wide")


def load_cloud_secrets() -> None:
    """On Streamlit Cloud, settings live in st.secrets. Copy the FORGEAI_* keys into the
    environment BEFORE the API reads its settings. Locally (no secrets file) nothing happens."""
    try:
        secrets = dict(st.secrets)
    except Exception:  # no .streamlit/secrets.toml on a local machine
        return
    for key, value in secrets.items():
        if key.startswith("FORGEAI_") and isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


load_cloud_secrets()

STYLE = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{STYLE}</style>", unsafe_allow_html=True)


@st.cache_resource
def start_api(url: str) -> str:
    """Start the embedded API if needed and return its mode."""
    return ensure_api(url)


@st.cache_resource
def get_client(url: str) -> ForgeClient:
    """Create and cache the API client."""
    return ForgeClient(url)


st.sidebar.title("🏭 ForgeAI")
st.sidebar.caption("The agent that builds agents")

api_url = st.sidebar.text_input(
    "API URL",
    os.environ.get("FORGEAI_API_URL", DEFAULT_API_URL),
)

# Start or connect to the API.
try:
    api_mode = start_api(api_url)
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

client = get_client(api_url)
st.session_state["client"] = client

# Verify backend connectivity.
try:
    health = client.health()
except ApiError as exc:
    st.sidebar.error("Backend not reachable")
    st.error(str(exc))
    st.stop()

st.sidebar.success(f"Connected · {health['provider']}")
st.sidebar.caption(f"API: {api_mode}")

with st.sidebar.expander("Models"):
    for role, model in health["models"].items():
        st.write(f"**{role}**: `{model}`")

if health.get("active_run"):
    st.sidebar.info(f"Running now: {health['active_run']}")

# Application navigation.
navigation = st.navigation(
    [
        st.Page("views/runs.py", title="Runs", icon="📋", default=True),
        st.Page("views/build.py", title="Build", icon="🏗️"),
        st.Page("views/report.py", title="Report", icon="📊"),
        st.Page("views/chat.py", title="Chat", icon="💬"),
    ]
)

navigation.run()