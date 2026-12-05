import asyncio
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agent import RunWorker
from .availability import physical_available
from .catalog import TASKS, WORKCELL_TASK, match_instruction
from .schemas import (
    TERMINAL_STATUSES,
    ArtifactList,
    EventList,
    RunAccepted,
    RunDetails,
    RunRequest,
    TaskItem,
    TaskList,
)
from .simulation import MockEnv, MockWorldModel, WorldModel
from .storage import RunStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Cursor = Annotated[int, Query(ge=0)]


@lru_cache(maxsize=len(TASKS))
def _preview(task_id: str) -> bytes:
    if task_id == WORKCELL_TASK:
        # The simulation worker owns the OpenGL context. Serve this frame as bytes.
        return (PROJECT_ROOT / "worldmind" / "assets" / "workcell-preview.jpg").read_bytes()
    environment = MockEnv()
    try:
        environment.reset(task_id, 42)
        return environment.observe().image
    finally:
        environment.close()


def create_app(
    *,
    data_directory: Path | None = None,
    world_model: WorldModel | None = None,
    batch_delay: float = 0.14,
) -> FastAPI:
    root = data_directory if data_directory is not None else Path(
        os.environ.get("WORLDMIND_STUDIO_DATA", PROJECT_ROOT / "local" / "studio")
    )
    store = RunStore(root)
    worker = RunWorker(store, world_model if world_model is not None else MockWorldModel(), batch_delay)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        store.initialize()
        store.recover_interrupted()
        worker.start()
        try:
            yield
        finally:
            await run_in_threadpool(worker.close)

    application = FastAPI(title="KineWeave Studio", lifespan=lifespan)

    def existing_run(run_id: str) -> RunDetails:
        run = store.get(run_id)
        if run is None:
            raise HTTPException(404, "未找到此运行。")
        return run

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def readiness() -> dict[str, str]:
        if not worker.ready:
            raise HTTPException(503, "任务执行器尚未就绪。")
        return {"status": "ready"}

    @application.get("/api/v1/models/status")
    def model_status() -> dict[str, str | bool]:
        available, reason = physical_available(PROJECT_ROOT)
        return {"model": "worldmind", "environment": "mujoco", "device": "cpu",
                "ready": worker.ready, "physical_dependencies_available": available,
                "physical_dependency_status": reason, "mock_ready": worker.ready}

    @application.get("/api/v1/tasks")
    def tasks() -> TaskList:
        return TaskList(tasks=[
            TaskItem(
                id=task.id,
                label=task.label,
                description=task.description,
                instruction=task.instruction,
                preview_url=f"/api/v1/tasks/{task.id}/preview",
                environment="mujoco" if task.id == WORKCELL_TASK else "mock",
            )
            for task in TASKS.values()
        ])

    @application.get("/api/v1/tasks/{task_id}/preview")
    def task_preview(task_id: str) -> Response:
        if task_id not in TASKS:
            raise HTTPException(404, "未找到此任务。")
        return Response(_preview(task_id), media_type="image/jpeg")

    @application.post("/api/v1/runs", status_code=202)
    def create_run(request: RunRequest) -> RunAccepted:
        if not worker.ready:
            raise HTTPException(503, "任务执行器尚未就绪。")
        task = match_instruction(request.instruction)
        from ..nextgen.runtime import is_goal_request, parse_goals
        goal_request = is_goal_request(request.instruction)
        if goal_request:
            try: parse_goals(request.instruction)
            except ValueError as exc: raise HTTPException(422, str(exc)) from exc
        if goal_request or (task is not None and task.id == WORKCELL_TASK):
            available, reason = physical_available(PROJECT_ROOT)
            if not available:
                raise HTTPException(503, f"物理工作站不可用：{reason}")
            request = request.model_copy(update={"model": "worldmind", "environment": "mujoco"})
        elif request.environment != "mock" or request.model != "mock":
            raise HTTPException(422, "该指令没有对应的物理场景。")
        run = store.create(request)
        worker.notify()
        return RunAccepted(run_id=run.run_id)

    @application.get("/api/v1/runs/{run_id}")
    def run_details(run_id: str) -> RunDetails:
        return existing_run(run_id)

    @application.post("/api/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> RunDetails:
        run = store.request_cancel(run_id)
        if run is None:
            raise HTTPException(404, "未找到此运行。")
        return run

    @application.get("/api/v1/runs/{run_id}/events")
    def run_events(run_id: str, after: Cursor = 0) -> EventList:
        existing_run(run_id)
        return EventList(events=store.events_after(run_id, after))

    @application.get("/api/v1/runs/{run_id}/artifacts")
    def run_artifacts(run_id: str) -> ArtifactList:
        existing_run(run_id)
        return ArtifactList(artifacts=store.artifacts(run_id))

    @application.get("/api/v1/runs/{run_id}/artifacts/{artifact_id}", response_class=FileResponse)
    def run_artifact(run_id: str, artifact_id: str) -> FileResponse:
        path = store.artifact_path(run_id, artifact_id)
        if path is None:
            raise HTTPException(404, "未找到此产物。")
        media_type = "application/json" if path.suffix == ".json" else "image/jpeg"
        return FileResponse(path, media_type=media_type)

    @application.websocket("/ws/runs/{run_id}")
    async def stream_events(websocket: WebSocket, run_id: str, after: Cursor = 0) -> None:
        await websocket.accept()
        try:
            while True:
                run = await run_in_threadpool(store.get, run_id)
                if run is None:
                    await websocket.close(code=1008)
                    return
                for event in await run_in_threadpool(store.events_after, run_id, after):
                    await websocket.send_json(event.model_dump(mode="json"))
                    after = event.sequence
                if run.status in TERMINAL_STATUSES and after >= run.last_sequence:
                    await websocket.close()
                    return
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.15)
                except TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    return
        except WebSocketDisconnect:
            return

    web_dist = PROJECT_ROOT / "apps" / "web" / "dist"
    if (web_dist / "index.html").is_file():
        application.mount("/", StaticFiles(directory=web_dist, html=True), name="web")

    return application


app = create_app()
