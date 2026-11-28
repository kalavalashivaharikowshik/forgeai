"""The UI's API client, tested with a fake transport: no server, no browser."""

import json

import embedded_api
import httpx
import pytest
from api_client import ApiError, ForgeClient
from components import (
    badge,
    esc,
    markdown_table,
    pct,
    pick_examples,
    ring,
    stage_cards,
    stage_checklist,
    stepper,
)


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


def test_start_run_sends_the_api_body():
    def handler(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/runs")
        assert json.loads(request.content) == {
            "name": "ship_ui",
            "brief": "A brief for the test.",
            "docs_folder": "demos/ship_spares/docs",
            "overwrite": False,
            "max_iterations": 2,
        }
        return httpx.Response(
            202, json={"name": "ship_ui", "status": "started", "poll": "/runs/ship_ui"}
        )

    reply = _client(handler).start_run(
        "ship_ui", "A brief for the test.", "demos/ship_spares/docs", max_iterations=2
    )
    assert reply["status"] == "started"


def test_upload_sends_multipart_files():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["content-type"].startswith("multipart/form-data")
        assert b'filename="parts.csv"' in request.content
        return httpx.Response(200, json={"docs_folder": "uploads/abc", "files": ["parts.csv"]})

    assert _client(handler).upload([("parts.csv", b"a,b\n1,2\n")])["docs_folder"] == "uploads/abc"


def test_checklist_marks_the_running_stage():
    rows = stage_checklist([{"name": "ledger"}, {"name": "intake"}], active=True, failed=False)
    assert [row["state"] for row in rows[:4]] == ["✅ done", "✅ done", "⏳ running", "⬜ pending"]


def test_checklist_marks_where_a_run_failed():
    rows = stage_checklist([{"name": "ledger"}], active=False, failed=True)
    assert [row["state"] for row in rows[:3]] == ["✅ done", "❌ failed", "⬜ pending"]


def test_pct_formats_fractions_and_missing_values():
    assert pct(0.903) == "90%"
    assert pct(1.0) == "100%"
    assert pct(None) == "—"


def test_markdown_table_handles_nested_values_and_long_cells():
    table = markdown_table([{"patch": {"target": "retrieval"}, "note": "x" * 50}], max_chars=10)
    row = table.splitlines()[2]
    assert '{"target"…' in row
    assert "xxxxxxxxx…" in row  # long cell shortened


def test_chat_posts_the_question():
    def handler(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/runs/ship_spares/chat")
        assert json.loads(request.content) == {"question": "What does SP-1002 cost?"}
        return httpx.Response(
            200,
            json={
                "answer": "USD 12 [C-0001].",
                "refused": False,
                "sources": [{"chunk_id": "C-0001", "document": "parts.csv", "location": "row 2"}],
            },
        )

    reply = _client(handler).chat("ship_spares", "What does SP-1002 cost?")
    assert reply["sources"][0]["document"] == "parts.csv"


def test_badge_escapes_html_and_checks_the_tone():
    assert "&lt;script&gt;" in badge("<script>", "bad")
    assert "fa-bad" in badge("x", "bad")
    assert "fa-neutral" in badge("x", "rainbow")  # unknown tone falls back safely


def test_ring_clamps_and_formats():
    assert "324deg" in ring(0.9, "overall") and "90%" in ring(0.9, "overall")
    assert "360deg" in ring(1.7, "overall")  # never more than a full circle
    assert "—" in ring(None, "overall")


def test_esc_keeps_line_breaks_but_not_tags():
    assert esc("a\n<b>") == "a<br>&lt;b&gt;"


def test_stepper_shows_each_state():
    rows = stage_checklist([{"name": "ledger", "detail": "67 facts"}], active=True, failed=False)
    tracker = stepper(rows)
    assert "fa-st-done" in tracker and "✓" in tracker
    assert "fa-st-running" in tracker  # the next stage is running
    assert 'title="67 facts"' in tracker  # hover shows the stage detail


def test_small_ring_has_its_own_size():
    assert "fa-ring-sm" in ring(0.5, "overall", small=True)
    assert "fa-ring-sm" not in ring(0.5, "overall")


def test_stage_cards_show_time_tokens_and_detail():
    cards = stage_cards(
        [{"name": "optimize", "seconds": 105.9, "tokens": 3528, "detail": "final v1"}]
    )
    assert "optimize" in cards and "105.9s" in cards and "3,528 tokens" in cards
    assert "final v1" in cards


def test_pick_examples_takes_one_question_per_category():
    cases = [
        {"category": "answerable", "question": "What does SP-1002 cost?"},
        {"category": "answerable", "question": "Is SP-1003 in stock?"},
        {"category": "multi_doc", "question": "Which supplier gives longer warranty?"},
        {"category": "out_of_scope", "question": "What's the weather in Mumbai?"},
    ]
    assert pick_examples(cases) == [
        "What does SP-1002 cost?",
        "Which supplier gives longer warranty?",
        "What's the weather in Mumbai?",
    ]  # no ambiguous case here, so three examples
    assert pick_examples([]) == []


def test_ensure_api_uses_a_running_api(monkeypatch):
    monkeypatch.setattr(embedded_api, "_is_up", lambda url: True)
    assert embedded_api.ensure_api("http://127.0.0.1:8000") == "external"


def test_ensure_api_never_embeds_for_a_remote_address(monkeypatch):
    monkeypatch.setattr(embedded_api, "_is_up", lambda url: False)
    assert embedded_api.ensure_api("https://api.example.com") == "external"
