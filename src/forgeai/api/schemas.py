"""Request and response bodies of the HTTP API."""

from typing import Any

from pydantic import Field

from forgeai.core.schemas import ForgeModel
from forgeai.factory import StageRecord

RUN_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,49}$"


class HealthResponse(ForgeModel):
    status: str
    version: str
    provider: str
    models: dict[str, str]
    active_run: str | None = None


class RunSummary(ForgeModel):
    name: str
    status: str
    headline: str = ""
    started_at: str = ""


class RunDetail(RunSummary):
    active: bool = False
    finished_at: str = ""
    error: str = ""
    settings: dict[str, Any] = Field(default_factory=dict)
    stages: list[StageRecord] = Field(default_factory=list)


class StartRunRequest(ForgeModel):
    name: str = Field(pattern=RUN_NAME_PATTERN, description="Folder name under runs/")
    brief: str = Field(min_length=10, max_length=2000)
    docs_folder: str = Field(description="Folder inside data/, e.g. 'demos/hr_policy/docs'")
    max_iterations: int | None = Field(default=None, ge=1, le=3)
    token_budget: int | None = Field(default=None, gt=0)
    overwrite: bool = False


class StartRunResponse(ForgeModel):
    name: str
    status: str = "started"
    poll: str


class ChatRequest(ForgeModel):
    question: str = Field(min_length=2, max_length=1000)


class Source(ForgeModel):
    chunk_id: str
    document: str
    location: str


class ChatResponse(ForgeModel):
    answer: str
    refused: bool
    sources: list[Source] = Field(default_factory=list)
    tokens: int = 0
    latency_s: float = 0.0
    error: str = ""


class UploadResponse(ForgeModel):
    docs_folder: str
    files: list[str]
