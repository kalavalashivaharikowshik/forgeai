"""The UI's API client, tested with a fake transport: no server, no browser."""

import httpx
import pytest
from api_client import ApiError, ForgeClient
from components import markdown_table


def _client(handler) -> ForgeClient:
    return ForgeClient("http://test", transport=httpx.MockTransport(handler))


def test_lists_runs():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/runs"
        return httpx.Response(200, json=[{"name": "ship_spares", "status": "ok"}])

    assert _client(handler).runs()[0]["name"] == "ship_spares"


def test_http_errors_show_the_api_detail():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Run 'nope' not found"})

    with pytest.raises(ApiError, match="404: Run 'nope' not found"):
        _client(handler).run("nope")


def test_unreachable_backend_says_how_to_start_it():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ApiError, match="forge serve"):
        _client(handler).health()


def test_markdown_table_escapes_pipes_and_handles_empty():
    table = markdown_table([{"run": "a|b", "status": "ok"}, {"run": "c", "status": None}])
    lines = table.splitlines()
    assert lines[0] == "| run | status |"
    assert lines[2] == "| a\\|b | ok |"  # a pipe inside a cell must not break the table
    assert lines[3] == "| c |  |"
    assert markdown_table([]) == "_(none)_"
