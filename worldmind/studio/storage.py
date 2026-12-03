import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .schemas import (
    TERMINAL_STATUSES,
    Artifact,
    ArtifactKind,
    FrameKind,
    RunDetails,
    RunError,
    RunEvent,
    RunRequest,
    RunStatus,
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _artifact_url(run_id: str, artifact_id: str) -> str:
    return f"/api/v1/runs/{run_id}/artifacts/{artifact_id}"


class RunStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.database_path = directory / "motus.sqlite3"

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.database_path, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                yield connection

    def initialize(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_sequence INTEGER NOT NULL DEFAULT 0,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS runs_status ON runs (status);
                CREATE TABLE IF NOT EXISTS events (
                    run_id TEXT NOT NULL REFERENCES runs (run_id),
                    sequence INTEGER NOT NULL,
                    type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    run_id TEXT NOT NULL REFERENCES runs (run_id),
                    artifact_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    PRIMARY KEY (run_id, artifact_id)
                );
                """
            )

    @staticmethod
    def _row(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
        return connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()

    @staticmethod
    def _details(row: sqlite3.Row) -> RunDetails:
        return RunDetails(
            **json.loads(row["request_json"]),
            **json.loads(row["state_json"]),
            run_id=row["run_id"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_sequence=row["last_sequence"],
            cancel_requested=bool(row["cancel_requested"]),
        )

    @staticmethod
    def _append(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        event_type: str,
        message: str,
        *,
        status: RunStatus | None = None,
        data: dict[str, Any] | None = None,
        changes: dict[str, Any] | None = None,
    ) -> RunEvent:
        new_status = status if status is not None else RunStatus(row["status"])
        state = json.loads(row["state_json"])
        state.update(changes or {})
        event = RunEvent(
            run_id=row["run_id"],
            sequence=row["last_sequence"] + 1,
            type=event_type,
            status=new_status,
            created_at=_timestamp(),
            data={"message": message, **(data or {})},
        )
        connection.execute(
            "INSERT INTO events (run_id, sequence, type, status, created_at, data_json) VALUES (?, ?, ?, ?, ?, ?)",
            (event.run_id, event.sequence, event.type, event.status, event.created_at, json.dumps(event.data)),
        )
        connection.execute(
            "UPDATE runs SET status = ?, updated_at = ?, last_sequence = ?, state_json = ? WHERE run_id = ?",
            (event.status, event.created_at, event.sequence, json.dumps(state), event.run_id),
        )
        return event

    def create(self, request: RunRequest) -> RunDetails:
        run_id = f"run_{uuid4().hex}"
        now = _timestamp()
        with self._connection(write=True) as connection:
            connection.execute(
                "INSERT INTO runs (run_id, request_json, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, request.model_dump_json(), RunStatus.PENDING, now, now),
            )
            row = self._row(connection, run_id)
            assert row is not None
            self._append(connection, row, "task.created", "任务已进入队列。")
            row = self._row(connection, run_id)
            assert row is not None
            return self._details(row)

    def claim_next(self) -> RunDetails | None:
        with self._connection(write=True) as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE status = ? ORDER BY rowid LIMIT 1", (RunStatus.PENDING,),
            ).fetchone()
            if row is None:
                return None
            self._append(connection, row, "task.planning", "开始解析指令。", status=RunStatus.PLANNING)
            claimed = self._row(connection, row["run_id"])
            assert claimed is not None
            return self._details(claimed)

    def get(self, run_id: str) -> RunDetails | None:
        with self._connection() as connection:
            row = self._row(connection, run_id)
            return self._details(row) if row is not None else None

    def record(
        self,
        run_id: str,
        event_type: str,
        message: str,
        *,
        status: RunStatus | None = None,
        data: dict[str, Any] | None = None,
        changes: dict[str, Any] | None = None,
    ) -> None:
        with self._connection(write=True) as connection:
            row = self._row(connection, run_id)
            if row is None or row["status"] in TERMINAL_STATUSES:
                raise RuntimeError(f"Cannot record an event for inactive run {run_id}.")
            self._append(connection, row, event_type, message, status=status, data=data, changes=changes)

    def request_cancel(self, run_id: str) -> RunDetails | None:
        with self._connection(write=True) as connection:
            row = self._row(connection, run_id)
            if row is None:
                return None
            if row["status"] not in TERMINAL_STATUSES and not row["cancel_requested"]:
                connection.execute("UPDATE runs SET cancel_requested = 1 WHERE run_id = ?", (run_id,))
                if row["status"] == RunStatus.PENDING:
                    self._append(connection, row, "task.cancelled", "排队中的任务已取消。", status=RunStatus.CANCELLED)
                else:
                    self._append(connection, row, "task.cancellation_requested", "已收到停止请求。")
                row = self._row(connection, run_id)
                assert row is not None
            return self._details(row)

    def is_cancel_requested(self, run_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute("SELECT cancel_requested FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return row is not None and bool(row["cancel_requested"])

    def finish(self, run_id: str, status: RunStatus, error: RunError | None = None) -> None:
        with self._connection(write=True) as connection:
            row = self._row(connection, run_id)
            if row is None or row["status"] in TERMINAL_STATUSES:
                return
            if row["cancel_requested"] or status == RunStatus.CANCELLED:
                self._append(connection, row, "task.cancelled", "任务已停止。", status=RunStatus.CANCELLED)
            elif status == RunStatus.SUCCESS:
                self._append(connection, row, "task.completed", "任务达到目标。", status=RunStatus.SUCCESS)
            else:
                assert error is not None
                self._append_failure(connection, row, error)

    @classmethod
    def _append_failure(cls, connection: sqlite3.Connection, row: sqlite3.Row, error: RunError) -> None:
        cls._append(
            connection,
            row,
            "task.failed",
            error.message,
            status=RunStatus.FAILED,
            data={"error_code": error.code},
            changes={"error": error.model_dump()},
        )

    def recover_interrupted(self) -> None:
        with self._connection(write=True) as connection:
            rows = connection.execute(
                "SELECT * FROM runs WHERE status IN (?, ?, ?)",
                (RunStatus.PLANNING, RunStatus.RUNNING, RunStatus.REPLANNING),
            ).fetchall()
            for row in rows:
                self._append_failure(
                    connection, row, RunError(code="interrupted", message="服务重启，中断的任务已结束。"),
                )

    def events_after(self, run_id: str, after: int) -> list[RunEvent]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM events WHERE run_id = ? AND sequence > ? ORDER BY sequence",
                (run_id, after),
            ).fetchall()
        return [
            RunEvent(
                run_id=row["run_id"],
                sequence=row["sequence"],
                type=row["type"],
                status=row["status"],
                created_at=row["created_at"],
                data=json.loads(row["data_json"]),
            )
            for row in rows
        ]

    def save_frame(self, run_id: str, kind: FrameKind, image: bytes) -> Artifact:
        return self._save_artifact(run_id, kind, image)

    def save_report(self, run_id: str, report: dict[str, Any]) -> Artifact:
        return self._save_artifact(run_id, "report", json.dumps(report, ensure_ascii=False).encode("utf-8"))

    def _save_artifact(self, run_id: str, kind: ArtifactKind, content: bytes) -> Artifact:
        artifact_id = uuid4().hex
        suffix = ".json" if kind == "report" else ".jpg"
        path = self.directory / "runs" / run_id / (artifact_id + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.write_bytes(content)
            with self._connection(write=True) as connection:
                connection.execute(
                    "INSERT INTO artifacts (run_id, artifact_id, kind) VALUES (?, ?, ?)",
                    (run_id, artifact_id, kind),
                )
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return Artifact(artifact_id=artifact_id, kind=kind, url=_artifact_url(run_id, artifact_id))

    def artifacts(self, run_id: str) -> list[Artifact]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT artifact_id, kind FROM artifacts WHERE run_id = ? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        return [
            Artifact(artifact_id=row["artifact_id"], kind=row["kind"], url=_artifact_url(run_id, row["artifact_id"]))
            for row in rows
        ]

    def artifact_path(self, run_id: str, artifact_id: str) -> Path | None:
        with self._connection() as connection:
            found = connection.execute(
                "SELECT kind FROM artifacts WHERE run_id = ? AND artifact_id = ?",
                (run_id, artifact_id),
            ).fetchone()
        if found is None:
            return None
        suffix = ".json" if found["kind"] == "report" else ".jpg"
        path = self.directory / "runs" / run_id / (artifact_id + suffix)
        return path if path.is_file() else None
