"""Tests for the HTTP API (FastAPI TestClient + FakeLLM + HashEmbedder, no Groq calls)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai.api import create_app
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.retrieval import HashEmbedder, Retriever
from forgeai.core.schemas import AgentGenome, PromptBlocks, RetrievalConfig
from forgeai.factory import RunManifest, StageRecord
from forgeai.ledger import build_ledger_from_folder

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
RETRIEVAL = RetrievalConfig(chunk_size=60, chunk_overlap=0, top_k=2, search_mode="hybrid")
BRIEF = "I need an HR assistant for shore staff."


def fake_factory(
    brief, docs_folder, run_dir, *, settings, llm, embedder, token_budget=None, say=print
):
    manifest = RunManifest(
        brief=brief, docs_folder=str(docs_folder), run_dir=str(run_dir), started_at="t0",
        finished_at="t1", status="ok", headline="demo passes 3/3",
        stages=[StageRecord(name="ledger", seconds=0.1, tokens=0, detail="ok")],
    )  # fmt: skip
    manifest.save(run_dir / "run.json")
    (run_dir / "REPORT.md").write_text("# ForgeAI report: demo\n", encoding="utf-8")
    return manifest


@pytest.fixture
def make_client(tmp_path: Path):
    def build(replies: list[str] | None = None):
        settings = Settings(
            _env_file=None,
            runs_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
        )
        (settings.data_dir / "demos" / "mini").mkdir(parents=True, exist_ok=True)
        app = create_app(
            settings,
            llm_factory=lambda: FakeLLM(replies or []),
            embedder_factory=HashEmbedder,
            factory_fn=fake_factory,
        )
        return TestClient(app), app.state.service, settings

    return build


def start(client: TestClient, name: str = "demo-1", **extra):
    body = {"name": name, "brief": BRIEF, "docs_folder": "demos/mini", **extra}
    return client.post("/runs", json=body)


def test_health_reports_provider_and_models(make_client):
    client, _, settings = make_client()
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["provider"] == settings.llm_provider
    assert body["models"]["agent"] == settings.agent_model


def test_invalid_run_name_is_rejected(make_client):
    client, _, _ = make_client()
    assert start(client, name="Bad Name!").status_code == 422


def test_docs_folder_outside_data_is_rejected(make_client):
    client, _, _ = make_client()
    response = client.post("/runs", json={"name": "x", "brief": BRIEF, "docs_folder": "../../"})
    assert response.status_code == 400


def test_start_run_and_read_its_status(make_client):
    client, service, _ = make_client()
    response = start(client)
    assert response.status_code == 202
    assert response.json()["poll"] == "/runs/demo-1"
    detail = client.get("/runs/demo-1").json()
    assert detail["status"] == "ok"
    assert detail["active"] is False
    assert detail["stages"][0]["name"] == "ledger"
    assert [run["name"] for run in client.get("/runs").json()] == ["demo-1"]
    assert service.active_run is None  # the slot was released


def test_only_one_run_at_a_time(make_client):
    client, service, _ = make_client()
    service.active_run = "busy"
    assert start(client).status_code == 409


def test_existing_run_is_not_overwritten_without_permission(make_client):
    client, service, settings = make_client()
    old = settings.runs_dir / "demo-1"
    old.mkdir(parents=True)
    (old / "keep.json").write_text("{}", encoding="utf-8")
    assert start(client).status_code == 409
    assert service.active_run is None
    assert start(client, overwrite=True).status_code == 202


def test_report_and_whitelisted_artifacts(make_client):
    client, _, _ = make_client()
    start(client)
    assert client.get("/runs/demo-1/report").text.startswith("# ForgeAI report")
    assert client.get("/runs/demo-1/artifacts/run.json").json()["status"] == "ok"
    assert client.get("/runs/demo-1/artifacts/secret.txt").status_code == 404


def test_upload_documents_is_safe(make_client):
    client, _, settings = make_client()
    policy = b"# Sick leave\n\nStaff get 12 days of paid sick leave per year.\n"
    response = client.post(
        "/documents", files=[("files", ("../../evil.md", policy, "text/markdown"))]
    )
    assert response.status_code == 200
    docs = response.json()["docs_folder"]
    assert docs.startswith("uploads/")
    assert (settings.data_dir / docs / "evil.md").exists()  # stayed inside its folder
    bad = client.post(
        "/documents", files=[("files", ("virus.exe", b"x", "application/octet-stream"))]
    )
    assert bad.status_code == 400


def test_chat_with_a_runs_agent(make_client):
    question = "How many sick leave days do I get?"
    ledger = build_ledger_from_folder(SAMPLE_FOLDER)[0]
    chunk = Retriever(ledger, RETRIEVAL, HashEmbedder()).search(question)[0].chunk.chunk_id
    reply = json.dumps({"answer": f"You get 12 days [{chunk}].", "refused": False})
    client, _, settings = make_client([reply])

    run_dir = settings.runs_dir / "chatty"
    run_dir.mkdir(parents=True)
    AgentGenome(
        name="hr_policy_assistant",
        prompt=PromptBlocks(
            role="You are an HR assistant for shore staff.",
            scope="You answer questions about leave and travel.",
            grounding_rule="Answer only from the context and cite chunk ids.",
            refusal_rules="Decline salary questions politely.",
            tone="Friendly.",
            output_format="Keep answers short and cite chunk ids.",
        ),
        retrieval=RETRIEVAL,
    ).save(run_dir / "agent_v0.json")
    RunManifest(
        brief="b", docs_folder=str(SAMPLE_FOLDER), run_dir=str(run_dir), started_at="t", status="ok"
    ).save(run_dir / "run.json")

    body = client.post("/runs/chatty/chat", json={"question": question}).json()
    assert body["answer"].startswith("You get 12 days")
    assert body["sources"][0]["chunk_id"] == chunk
    assert body["sources"][0]["document"] == "leave_policy.md"


def test_chat_with_unknown_run_is_404(make_client):
    client, _, _ = make_client()
    assert client.post("/runs/nope/chat", json={"question": "Hello?"}).status_code == 404


def test_root_redirects_to_the_docs(make_client):
    client, _, _ = make_client()
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"
