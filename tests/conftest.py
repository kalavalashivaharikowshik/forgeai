"""Shared pytest setup, loaded automatically by pytest.

Unit tests must not depend on the developer's machine. Tools like VS Code can copy
.env into the terminal as environment variables, and environment variables beat
everything else in our Settings. So before every UNIT test we remove all FORGEAI_*
variables. LIVE tests keep them, because they need the real API key.
"""

import os

import pytest


@pytest.fixture(autouse=True)
def isolate_forgeai_environment(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if request.node.get_closest_marker("live"):
        return  # live tests use the real provider and key
    for name in list(os.environ):
        if name.startswith("FORGEAI_"):
            monkeypatch.delenv(name, raising=False)
