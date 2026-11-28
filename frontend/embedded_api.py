"""Start the ForgeAI API inside the Streamlit process when no separate API is running.

Hosts like Streamlit Community Cloud run a single program. Locally, if `forge serve` is
running, the UI uses it ("external"); otherwise the API starts in a background thread
("embedded"). Only local addresses are ever embedded.
"""

import threading
import time

import httpx
import uvicorn

LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def _is_up(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def ensure_api(url: str) -> str:
    """Returns 'external' (an API already answers, or the URL is remote) or 'embedded'."""
    address = httpx.URL(url)
    if _is_up(url) or address.host not in LOCAL_HOSTS:
        return "external"

    from forgeai.api.app import app  # imported only when we really need to embed it

    config = uvicorn.Config(app, host="127.0.0.1", port=address.port or 8000, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True, name="forgeai-api").start()
    for _ in range(120):  # up to 60 seconds
        if _is_up(url):
            return "embedded"
        time.sleep(0.5)
    raise RuntimeError("The embedded ForgeAI API did not start within 60 seconds.")
