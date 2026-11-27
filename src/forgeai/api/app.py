"""The ForgeAI HTTP API.

Run it with:   forge serve          (or: uvicorn forgeai.api.app:app)
Then open:     http://127.0.0.1:8000/docs   (interactive Swagger UI)
"""

import json
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, RedirectResponse

from forgeai import __version__
from forgeai.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    RunDetail,
    RunSummary,
    Source,
    StartRunRequest,
    StartRunResponse,
    UploadResponse,
)
from forgeai.api.service import Service
from forgeai.config import Settings, get_settings
from forgeai.core.llm import LLMClient, get_llm
from forgeai.core.retrieval import Embedder, get_embedder
from forgeai.factory import FactoryError, RunManifest, prepare_run_dir, run_factory
from forgeai.ledger.loaders import SUPPORTED_EXTENSIONS

logger = logging.getLogger("forgeai.api")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file


def _load_manifest(run_dir: Path) -> RunManifest | None:
    path = run_dir / "run.json"
    return RunManifest.load(path) if path.exists() else None


def _execute(service: Service, name: str, kwargs: dict[str, Any]) -> None:
    """Background job: run the factory; failures are recorded in run.json."""
    run_dir = kwargs["run_dir"]
    try:
        service.factory_fn(
            kwargs["brief"],
            kwargs["docs"],
            run_dir,
            settings=kwargs["settings"],
            llm=service.llm,
            embedder=service.embedder,
            token_budget=kwargs["token_budget"],
            say=logger.info,
        )
    except Exception as exc:
        logger.exception("Run %s failed", name)
        if not (run_dir / "run.json").exists():  # failed before the factory could record it
            RunManifest(
                brief=kwargs["brief"],
                docs_folder=str(kwargs["docs"]),
                run_dir=str(run_dir),
                started_at="",
                status="failed",
                error=str(exc),
            ).save(run_dir / "run.json")
    finally:
        service.finish()


def create_app(
    settings: Settings | None = None,
    *,
    llm_factory: Callable[[], LLMClient] | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
    factory_fn: Callable[..., RunManifest] = run_factory,
) -> FastAPI:
    settings = settings or get_settings()
    service = Service(
        settings,
        llm_factory or (lambda: get_llm(settings)),
        embedder_factory or (lambda: get_embedder(settings)),
        factory_fn,
    )
    app = FastAPI(
        title="ForgeAI API",
        version=__version__,
        description=(
            "The agent that builds agents: start runs, read honest reports, chat with agents."
        ),
    )
    app.state.service = service

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            provider=settings.llm_provider,
            models={
                "factory": settings.factory_model,
                "agent": settings.agent_model,
                "judge": settings.judge_model,
            },
            active_run=service.active_run,
        )

    @app.get("/runs", response_model=list[RunSummary])
    def list_runs() -> list[RunSummary]:
        if not settings.runs_dir.exists():
            return []
        summaries = []
        for folder in sorted(settings.runs_dir.iterdir()):
            manifest = _load_manifest(folder) if folder.is_dir() else None
            if manifest:
                summaries.append(
                    RunSummary(
                        name=folder.name,
                        status=manifest.status,
                        headline=manifest.headline,
                        started_at=manifest.started_at,
                    )
                )
        return summaries

    @app.get("/runs/{name}", response_model=RunDetail)
    def get_run(name: str) -> RunDetail:
        run_dir = service.existing_run_dir(name)
        manifest = _load_manifest(run_dir)
        if manifest is None:
            if service.active_run == name:
                return RunDetail(name=name, status="starting", active=True)
            raise HTTPException(status_code=404, detail="This folder has no run.json")
        return RunDetail(
            name=name,
            status=manifest.status,
            headline=manifest.headline,
            started_at=manifest.started_at,
            finished_at=manifest.finished_at,
            error=manifest.error,
            settings=manifest.settings,
            stages=manifest.stages,
            active=service.active_run == name,
        )

    @app.post("/runs", status_code=202, response_model=StartRunResponse)
    def start_run(body: StartRunRequest, background: BackgroundTasks) -> StartRunResponse:
        docs = service.resolve_docs(body.docs_folder)
        run_dir = service.run_dir(body.name)
        service.start(body.name)
        try:
            prepare_run_dir(run_dir, body.overwrite)
        except FactoryError as exc:
            service.finish()
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        run_settings = settings
        if body.max_iterations:
            run_settings = settings.model_copy(update={"max_iterations": body.max_iterations})
        background.add_task(
            _execute,
            service,
            body.name,
            {
                "brief": body.brief,
                "docs": docs,
                "run_dir": run_dir,
                "settings": run_settings,
                "token_budget": body.token_budget or settings.run_token_budget,
            },
        )
        return StartRunResponse(name=body.name, poll=f"/runs/{body.name}")

    @app.get("/runs/{name}/report", response_class=PlainTextResponse)
    def get_report(name: str) -> PlainTextResponse:
        path = service.existing_run_dir(name) / "REPORT.md"
        if not path.exists():
            raise HTTPException(status_code=404, detail="REPORT.md is not ready yet")
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")

    @app.get("/runs/{name}/artifacts/{file_name}")
    def get_artifact(name: str, file_name: str) -> Any:
        return json.loads(service.artifact_path(name, file_name).read_text(encoding="utf-8"))

    @app.post("/runs/{name}/chat", response_model=ChatResponse)
    def chat(name: str, body: ChatRequest) -> ChatResponse:
        runner = service.runner_for(name)
        trace = runner.ask(body.question)
        sources = [
            Source(chunk_id=chunk_id, document=chunk.doc_name, location=chunk.location)
            for chunk_id in trace.citations
            if (chunk := runner.chunk(chunk_id)) is not None
        ]
        return ChatResponse(
            answer=trace.answer,
            refused=trace.refused,
            sources=sources,
            tokens=trace.tokens,
            latency_s=trace.latency_s,
            error=trace.error,
        )

    @app.post("/documents", response_model=UploadResponse)
    async def upload_documents(files: Annotated[list[UploadFile], File()]) -> UploadResponse:
        folder_id = uuid.uuid4().hex[:12]
        folder = settings.data_dir / "uploads" / folder_id
        saved: list[str] = []
        for upload in files:
            file_name = Path(upload.filename or "").name  # drop any '../' or folders
            if Path(file_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"'{file_name}' is not supported. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
                    ),
                )
            content = await upload.read()
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"'{file_name}' is larger than 20 MB")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / file_name).write_bytes(content)
            saved.append(file_name)
        return UploadResponse(docs_folder=f"uploads/{folder_id}", files=saved)

    return app


app = create_app()
