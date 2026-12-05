from dataclasses import replace
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app_factory(tmp_path):
    from worldmind.studio.main import create_app

    return lambda **options: create_app(data_directory=tmp_path, batch_delay=0, **options)


@pytest.fixture
def client(app_factory):
    with TestClient(app_factory()) as connected:
        yield connected


def submit(client, instruction="堆叠两个积木", **config):
    response = client.post("/api/v1/runs", json={"instruction": instruction, "config": config})
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "pending"
    return response.json()["run_id"]


def wait_for_terminal(client, run_id, timeout=12):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        response = client.get(f"/api/v1/runs/{run_id}")
        assert response.status_code == 200
        run = response.json()
        if run["status"] in {"success", "failed", "cancelled"}:
            return run
        sleep(0.025)
    pytest.fail(f"Run {run_id} did not reach a terminal state.")


def events_for(client, run_id, after=0):
    response = client.get(f"/api/v1/runs/{run_id}/events", params={"after": after})
    assert response.status_code == 200
    return response.json()["events"]


def test_catalog_provides_a_camera_preview(client):
    response = client.get("/api/v1/tasks")
    assert response.status_code == 200
    tasks = response.json()["tasks"]
    assert {task["id"] for task in tasks} == {
        "unified_workcell",
        "stack_blocks_two",
        "stack_blocks_three",
        "place_object_basket",
        "handover_block",
        "place_dual_shoes",
        "press_stapler",
    }
    image = client.get(tasks[0]["preview_url"])
    assert image.headers["content-type"] == "image/jpeg"
    assert image.content.startswith(b"\xff\xd8")


@pytest.mark.parametrize(
    ("instruction", "task_id", "goals"),
    [
        ("将红色积木放到蓝色积木上。如果任务失败，检查环境并重新执行任务。", "stack_blocks_two", 1),
        ("Stack three blocks.", "stack_blocks_three", 2),
        ("将物体放入篮子", "place_object_basket", 1),
        ("使用双臂交接积木", "handover_block", 1),
        ("Place both shoes in the shoebox", "place_dual_shoes", 2),
        ("按压订书机", "press_stapler", 1),
    ],
)
def test_each_task_reaches_its_scene_goal(client, instruction, task_id, goals):
    run_id = submit(client, instruction, seed=42)
    run = wait_for_terminal(client, run_id)
    assert run["status"] == "success", run
    assert run["task_id"] == task_id
    assert run["evaluation"] == {"success": True, "goals_completed": goals, "goals_total": goals}
    assert run["control_cycles"] >= 1
    assert client.get(run["observation_url"]).content.startswith(b"\xff\xd8")
    assert client.get(run["prediction_url"]).content.startswith(b"\xff\xd8")
    artifacts = client.get(f"/api/v1/runs/{run_id}/artifacts").json()["artifacts"]
    assert {artifact["kind"] for artifact in artifacts} == {"observation", "prediction"}


def test_websocket_replays_only_events_after_the_cursor(client):
    run_id = submit(client)
    run = wait_for_terminal(client, run_id)
    events = events_for(client, run_id)
    assert [event["sequence"] for event in events] == list(range(1, run["last_sequence"] + 1))
    assert events[0]["type"] == "task.created"
    assert events[-1]["type"] == "task.completed"
    assert events_for(client, run_id, after=3) == events[3:]
    with client.websocket_connect(f"/ws/runs/{run_id}?after=3") as socket:
        assert [socket.receive_json() for _ in events[3:]] == events[3:]


def test_unknown_instruction_finishes_before_loading_a_scene(client):
    run_id = submit(client, "请跳舞")
    run = wait_for_terminal(client, run_id)
    assert run["status"] == "failed"
    assert run["error"]["code"] == "unsupported_task"
    assert "environment.ready" not in {event["type"] for event in events_for(client, run_id)}


def test_action_horizon_and_provider_are_validated_at_submission(client):
    for body in (
        {"instruction": "堆叠两个积木", "config": {"execution_horizon": 49}},
        {"instruction": "堆叠两个积木", "model": "motus"},
        {"instruction": "   "},
    ):
        assert client.post("/api/v1/runs", json=body).status_code == 422


def test_control_limit_writes_a_failed_terminal_state(client):
    run_id = submit(client, max_control_cycles=1, execution_horizon=1)
    run = wait_for_terminal(client, run_id)
    assert run["status"] == "failed"
    assert run["error"]["code"] == "control_limit_reached"
    assert run["control_cycles"] == 1


def test_horizon_one_still_completes_a_task(client):
    run_id = submit(client, execution_horizon=1)
    run = wait_for_terminal(client, run_id, timeout=45)
    assert run["status"] == "success", run
    assert run["control_cycles"] > 1
    executions = [event for event in events_for(client, run_id) if event["type"] == "action.executed"]
    assert all(event["data"]["steps"] == 1 for event in executions)


@pytest.mark.parametrize("invalid_chunks", [1, 2])
def test_invalid_actions_trigger_bounded_replanning(app_factory, invalid_chunks):
    from worldmind.studio.simulation import MockWorldModel

    class InvalidModel:
        def __init__(self):
            self.remaining = invalid_chunks
            self.model = MockWorldModel()

        def predict(self, observation, instruction):
            result = self.model.predict(observation, instruction)
            if self.remaining == 0:
                return result
            self.remaining -= 1
            invalid = (1.5, *result.actions[0][1:])
            return replace(result, actions=(invalid, *result.actions[1:]))

    with TestClient(app_factory(world_model=InvalidModel())) as connected:
        run_id = submit(connected, max_retries=1)
        run = wait_for_terminal(connected, run_id)
        seen = [event["type"] for event in events_for(connected, run_id)]
        assert run["retry_count"] == 1
        assert "task.replanning" in seen
        if invalid_chunks == 1:
            assert run["status"] == "success", run
            assert seen.index("action.rejected") < seen.index("action.executed")
        else:
            assert run["status"] == "failed"
            assert run["error"]["code"] == "invalid_action"
            assert "action.executed" not in seen


def test_cancellation_stops_queued_and_running_jobs(app_factory):
    from worldmind.studio.simulation import MockWorldModel

    started, released = Event(), Event()

    class PausedModel:
        def predict(self, observation, instruction):
            started.set()
            if not released.wait(8):
                raise TimeoutError("Test did not release the predictor.")
            return MockWorldModel().predict(observation, instruction)

    with TestClient(app_factory(world_model=PausedModel())) as connected:
        running_id = submit(connected)
        try:
            assert started.wait(5)
            queued_id = submit(connected, "按压订书机")
            queued_path = f"/api/v1/runs/{queued_id}"
            assert connected.get(queued_path).json()["status"] == "pending"
            assert connected.post(f"{queued_path}/cancel").json()["status"] == "cancelled"
            assert connected.post(f"/api/v1/runs/{running_id}/cancel").status_code == 200
        finally:
            released.set()
        for run_id in (running_id, queued_id):
            assert wait_for_terminal(connected, run_id)["status"] == "cancelled"
            assert "action.executed" not in {event["type"] for event in events_for(connected, run_id)}
        assert connected.post(f"{queued_path}/cancel").json()["status"] == "cancelled"
        assert sum(event["type"] == "task.cancelled" for event in events_for(connected, queued_id)) == 1


def test_restart_keeps_finished_runs_and_marks_interrupted_work(app_factory, tmp_path):
    from worldmind.studio.schemas import RunRequest
    from worldmind.studio.storage import RunStore

    with TestClient(app_factory()) as connected:
        finished_id = submit(connected, "按压订书机")
        assert wait_for_terminal(connected, finished_id)["status"] == "success"
        saved_events = events_for(connected, finished_id)

    store = RunStore(tmp_path)
    interrupted_id = store.create(RunRequest(instruction="堆叠两个积木")).run_id
    assert store.claim_next().run_id == interrupted_id
    pending_id = store.create(RunRequest(instruction="将物体放入篮子")).run_id

    with TestClient(app_factory()) as connected:
        assert events_for(connected, finished_id) == saved_events
        interrupted = connected.get(f"/api/v1/runs/{interrupted_id}").json()
        assert interrupted["status"] == "failed"
        assert interrupted["error"]["code"] == "interrupted"
        assert wait_for_terminal(connected, pending_id)["status"] == "success"


def test_physical_dependency_unavailable_is_not_queued(client, monkeypatch):
    monkeypatch.setattr('worldmind.studio.main.physical_available', lambda root: (False, 'missing mujoco'))
    status = client.get('/api/v1/models/status').json()
    assert status['ready'] and not status['physical_dependencies_available']
    response = client.post('/api/v1/runs', json={'instruction': '混合工作站'})
    assert response.status_code == 503
