"""Shared state of the API: settings, lazy LLM/embedder, the active run, cached chat runners."""

import re
import threading
from collections.abc import Callable
from pathlib import Path

from fastapi import HTTPException

from forgeai.config import Settings
from forgeai.core.llm import LLMClient
from forgeai.core.retrieval import Embedder
from forgeai.factory import RunManifest
from forgeai.runner import AgentRunner, load_runner

RUN_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")
AGENT_FILE_RE = re.compile(r"^agent_v\d+\.json$")
ARTIFACTS = {
    "run.json",
    "requirements.json",
    "grounding.json",
    "intake_transcript.json",
    "generation_report.json",
    "evals.json",
    "exam_report.json",
    "iteration_log.json",
    "passport.json",
    "agent_final.json",
}


class Service:
    def __init__(
        self,
        settings: Settings,
        llm_factory: Callable[[], LLMClient],
        embedder_factory: Callable[[], Embedder],
        factory_fn: Callable[..., RunManifest],
    ) -> None:
        self.settings = settings
        self.factory_fn = factory_fn
        self._llm_factory = llm_factory
        self._embedder_factory = embedder_factory
        self._llm: LLMClient | None = None
        self._embedder: Embedder | None = None
        self._lock = threading.Lock()
        self.active_run: str | None = None
        self._runners: dict[tuple[str, float], AgentRunner] = {}

    # ---------- lazy resources (created on first use, not at startup) ----------
    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = self._llm_factory()
        return self._llm

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = self._embedder_factory()
        return self._embedder

    # ---------- safe paths ----------
    def run_dir(self, name: str) -> Path:
        if not RUN_NAME_RE.match(name):
            raise HTTPException(status_code=400, detail="Invalid run name")
        return self.settings.runs_dir / name

    def existing_run_dir(self, name: str) -> Path:
        folder = self.run_dir(name)
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"Run '{name}' not found")
        return folder

    def resolve_docs(self, relative: str) -> Path:
        """Document folders must live inside data/ - no '../' escapes."""
        base = self.settings.data_dir.resolve()
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or not path.is_dir():
            raise HTTPException(
                status_code=400,
                detail="docs_folder must be an existing folder inside the data directory",
            )
        return path

    def artifact_path(self, name: str, file_name: str) -> Path:
        if file_name not in ARTIFACTS and not AGENT_FILE_RE.match(file_name):
            raise HTTPException(status_code=404, detail="Unknown artifact")
        path = self.existing_run_dir(name) / file_name
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"{file_name} not found for this run")
        return path

    # ---------- one run at a time ----------
    def start(self, name: str) -> None:
        with self._lock:
            if self.active_run:
                raise HTTPException(
                    status_code=409,
                    detail=f"Run '{self.active_run}' is still in progress (one run at a time "
                    "protects the API rate limits)",
                )
            self.active_run = name

    def finish(self) -> None:
        with self._lock:
            self.active_run = None

    # ---------- chat ----------
    def runner_for(self, name: str) -> AgentRunner:
        run_dir = self.existing_run_dir(name)
        agent = run_dir / "agent_final.json"
        if not agent.exists():
            agent = run_dir / "agent_v0.json"
        manifest_file = run_dir / "run.json"
        if not agent.exists() or not manifest_file.exists():
            raise HTTPException(status_code=404, detail="This run has no finished agent yet")
        docs = Path(RunManifest.load(manifest_file).docs_folder)
        key = (name, agent.stat().st_mtime)  # a new agent file -> a new runner
        if key not in self._runners:
            self._runners[key] = load_runner(
                agent, docs, settings=self.settings, llm=self.llm, embedder=self.embedder
            )
        return self._runners[key]
