from time import monotonic, sleep

from fastapi.testclient import TestClient

from worldmind.studio.main import create_app


def test_studio_runs_mixed_mujoco_scene_and_serves_result(tmp_path):
    with TestClient(create_app(data_directory=tmp_path)) as client:
        task = next(item for item in client.get("/api/v1/tasks").json()["tasks"]
                    if item["id"] == "unified_workcell")
        assert task["environment"] == "mujoco"
        response = client.post("/api/v1/runs", json={"instruction": task["instruction"]})
        assert response.status_code == 202
        url = "/api/v1/runs/" + response.json()["run_id"]
        deadline = monotonic() + 35
        while monotonic() < deadline:
            run = client.get(url).json()
            if run["status"] in {"success", "failed", "cancelled"}:
                break
            sleep(.12)
        assert run["status"] == "success", run
        assert run["environment"] == "mujoco"
        assert run["evaluation"] == {"success": True, "goals_completed": 3, "goals_total": 3}
        assert client.get(run["observation_url"]).headers["content-type"] == "image/jpeg"
        result = client.get(run["report_url"])
        assert result.headers["content-type"] == "application/json"
        assert result.json()["goals"] == {"pushed": True, "stacked": True, "sorted": True}
