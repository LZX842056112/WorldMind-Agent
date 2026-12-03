from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RunStatus(StrEnum):
    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    REPLANNING = "replanning"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = {RunStatus.SUCCESS, RunStatus.FAILED, RunStatus.CANCELLED}


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    execution_horizon: int = Field(default=12, ge=1, le=48)
    max_control_cycles: int = Field(default=100, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=3)


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    instruction: str = Field(min_length=1, max_length=500)
    model: Literal["mock", "worldmind"] = "mock"
    environment: Literal["mock", "mujoco"] = "mock"
    config: RunConfig = Field(default_factory=RunConfig)


class RunAccepted(BaseModel):
    run_id: str
    status: RunStatus = RunStatus.PENDING


class RunError(BaseModel):
    code: str
    message: str


class Evaluation(BaseModel):
    success: bool
    goals_completed: int
    goals_total: int


class RunDetails(RunRequest):
    run_id: str
    status: RunStatus
    created_at: str
    updated_at: str
    last_sequence: int
    cancel_requested: bool
    task_id: str | None = None
    control_cycles: int = 0
    retry_count: int = 0
    observation_url: str | None = None
    prediction_url: str | None = None
    report_url: str | None = None
    inference_time_ms: float | None = None
    evaluation: Evaluation | None = None
    error: RunError | None = None


class RunEvent(BaseModel):
    run_id: str
    sequence: int
    type: str
    status: RunStatus
    created_at: str
    data: dict[str, Any]


class EventList(BaseModel):
    events: list[RunEvent]


class TaskItem(BaseModel):
    id: str
    label: str
    description: str
    instruction: str
    preview_url: str
    environment: Literal["mock", "mujoco"] = "mock"


class TaskList(BaseModel):
    tasks: list[TaskItem]


FrameKind = Literal["observation", "prediction"]
ArtifactKind = Literal["observation", "prediction", "report"]


class Artifact(BaseModel):
    artifact_id: str
    kind: ArtifactKind
    url: str


class ArtifactList(BaseModel):
    artifacts: list[Artifact]
