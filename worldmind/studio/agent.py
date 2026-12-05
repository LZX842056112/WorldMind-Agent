import logging
from threading import Event, Thread
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .catalog import WORKCELL_TASK, match_instruction
from .schemas import RunDetails, RunError, RunStatus
from .simulation import MockEnv, Observation, Prediction, SimulationEnv, WorldModel, validate_chunk
from .storage import RunStore

logger = logging.getLogger(__name__)


class RunCancelled(Exception):
    pass


class RunFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.error = RunError(code=code, message=message)


class AgentState(TypedDict, total=False):
    task_id: str
    observation: Observation
    observation_url: str
    prediction: Prediction
    issue: RunError | None
    control_cycles: int
    retry_count: int
    moved: bool
    success: bool


class AgentRun:
    def __init__(
        self,
        run: RunDetails,
        store: RunStore,
        environment: SimulationEnv,
        model: WorldModel,
        stopping: Event,
        batch_delay: float,
    ) -> None:
        self.run = run
        self.store = store
        self.environment = environment
        self.model = model
        self.stopping = stopping
        self.batch_delay = batch_delay

    def _check_active(self) -> None:
        if self.stopping.is_set():
            raise RunFailure("interrupted", "服务停止，任务已中断。")
        if self.store.is_cancel_requested(self.run.run_id):
            raise RunCancelled()

    def plan(self, state: AgentState) -> AgentState:
        self._check_active()
        task = match_instruction(self.run.instruction)
        if task is None:
            raise RunFailure("unsupported_task", "无法匹配指令。请从任务目录选择一项任务。")
        self.store.record(
            self.run.run_id,
            "plan.generated",
            f"已匹配任务。{task.label}。",
            data={"task_id": task.id},
            changes={"task_id": task.id},
        )
        return {"task_id": task.id}

    def reset(self, state: AgentState) -> AgentState:
        self._check_active()
        self.environment.reset(state["task_id"], self.run.config.seed)
        self.store.record(
            self.run.run_id, "environment.ready", "模拟场景就绪。", status=RunStatus.RUNNING,
        )
        return {}

    def observe(self, state: AgentState) -> AgentState:
        self._check_active()
        observation = self.environment.observe()
        existing = state.get("observation")
        if existing is not None and existing.image == observation.image:
            url = state["observation_url"]
        else:
            url = self.store.save_frame(self.run.run_id, "observation", observation.image).url
        self.store.record(
            self.run.run_id,
            "observation.updated",
            "已读取场景状态。",
            status=RunStatus.RUNNING,
            data={"image_url": url},
            changes={"observation_url": url},
        )
        return {"observation": observation, "observation_url": url}

    def predict(self, state: AgentState) -> AgentState:
        self._check_active()
        self.store.record(self.run.run_id, "inference.started", "模拟模型正在生成动作。")
        start = perf_counter()
        prediction = self.model.predict(state["observation"], self.run.instruction)
        duration = round((perf_counter() - start) * 1000, 1)
        self._check_active()
        url = None
        if prediction.preview is not None:
            url = self.store.save_frame(self.run.run_id, "prediction", prediction.preview).url
        self.store.record(
            self.run.run_id,
            "inference.completed",
            "已生成模拟动作序列。",
            data={
                "action_shape": [len(prediction.actions), len(prediction.actions[0]) if prediction.actions else 0],
                "prediction_url": url,
                "inference_time_ms": duration,
            },
            changes={"prediction_url": url, "inference_time_ms": duration},
        )
        return {"prediction": prediction}

    def validate(self, state: AgentState) -> AgentState:
        self._check_active()
        reason = validate_chunk(state["prediction"].actions)
        if reason is None:
            return {"issue": None}
        self.store.record(self.run.run_id, "action.rejected", reason)
        return {"issue": RunError(code="invalid_action", message=reason)}

    def execute(self, state: AgentState) -> AgentState:
        actions = state["prediction"].actions[:self.run.config.execution_horizon]
        self.stopping.wait(self.batch_delay)
        for action in actions:
            self._check_active()
            self.environment.step(action)
        observation = self.environment.observe()
        url = self.store.save_frame(self.run.run_id, "observation", observation.image).url
        cycle = state["control_cycles"] + 1
        self.store.record(
            self.run.run_id,
            "action.executed",
            f"已执行 {len(actions)} 步动作。",
            data={"steps": len(actions), "control_cycles": cycle, "image_url": url},
            changes={"control_cycles": cycle, "observation_url": url},
        )
        return {
            "control_cycles": cycle,
            "moved": observation != state["observation"],
            "observation": observation,
            "observation_url": url,
        }

    def evaluate(self, state: AgentState) -> AgentState:
        self._check_active()
        evaluation = self.environment.evaluate()
        result = evaluation.model_dump()
        self.store.record(
            self.run.run_id,
            "evaluation.completed",
            f"已完成 {evaluation.goals_completed}/{evaluation.goals_total} 项场景目标。",
            data=result,
            changes={"evaluation": result},
        )
        if not evaluation.success and state["control_cycles"] >= self.run.config.max_control_cycles:
            raise RunFailure("control_limit_reached", "已达到控制轮次上限。")
        issue = None
        if not evaluation.success and not state["moved"]:
            issue = RunError(code="no_progress", message="场景状态无进展。")
        return {"success": evaluation.success, "issue": issue}

    def replan(self, state: AgentState) -> AgentState:
        self._check_active()
        issue = state["issue"]
        assert issue is not None
        if state["retry_count"] >= self.run.config.max_retries:
            raise RunFailure(issue.code, f"已达到重规划上限。{issue.message}")
        attempts = state["retry_count"] + 1
        self.store.record(
            self.run.run_id,
            "task.replanning",
            f"重新观察场景。重规划次数 {attempts}。",
            status=RunStatus.REPLANNING,
            data={"retry_count": attempts, "reason": issue.code},
            changes={"retry_count": attempts},
        )
        return {"retry_count": attempts, "issue": None}

    def invoke(self) -> None:
        graph = StateGraph(AgentState)
        graph.add_node("plan", self.plan)
        graph.add_node("reset", self.reset)
        graph.add_node("observe", self.observe)
        graph.add_node("predict", self.predict)
        graph.add_node("validate", self.validate)
        graph.add_node("execute", self.execute)
        graph.add_node("evaluate", self.evaluate)
        graph.add_node("replan", self.replan)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "reset")
        graph.add_edge("reset", "observe")
        graph.add_edge("observe", "predict")
        graph.add_edge("predict", "validate")
        graph.add_conditional_edges(
            "validate", lambda state: "replan" if state["issue"] else "execute", ["replan", "execute"],
        )
        graph.add_edge("execute", "evaluate")

        def next_node(state: AgentState) -> str:
            if state["success"]:
                return END
            return "replan" if state["issue"] else "observe"

        graph.add_conditional_edges("evaluate", next_node, [END, "replan", "observe"])
        graph.add_edge("replan", "observe")
        budget = 16 + self.run.config.max_control_cycles * 6 + self.run.config.max_retries * 6
        graph.compile().invoke(
            {"control_cycles": 0, "retry_count": 0},
            config={"recursion_limit": budget},
        )


class RunWorker:
    def __init__(self, store: RunStore, model: WorldModel, batch_delay: float) -> None:
        self.store = store
        self.model = model
        self.batch_delay = batch_delay
        self._wake = Event()
        self._stopping = Event()
        self._thread: Thread | None = None

    @property
    def ready(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stopping.is_set()

    def start(self) -> None:
        self._stopping.clear()
        self._thread = Thread(target=self._work, name="motus-run-worker", daemon=True)
        self._thread.start()

    def notify(self) -> None:
        self._wake.set()

    def close(self) -> None:
        self._stopping.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()

    def _work(self) -> None:
        while True:
            self._wake.clear()
            if self._stopping.is_set():
                return
            run = self.store.claim_next()
            if run is None:
                self._wake.wait()
            else:
                self._execute_run(run)

    def _execute_run(self, run: RunDetails) -> None:
        try:
            if run.environment == "mujoco":
                self._run_workcell(run)
            else:
                environment = MockEnv()
                try:
                    AgentRun(run, self.store, environment, self.model, self._stopping, self.batch_delay).invoke()
                finally:
                    environment.close()
        except RunCancelled:
            self.store.finish(run.run_id, RunStatus.CANCELLED)
        except RunFailure as failure:
            self.store.finish(run.run_id, RunStatus.FAILED, failure.error)
        except Exception:
            logger.exception("Run %s failed", run.run_id)
            error = RunError(code="execution_error", message="执行中出现错误。请检查服务日志。")
            self.store.finish(run.run_id, RunStatus.FAILED, error)
        else:
            self.store.finish(run.run_id, RunStatus.SUCCESS)

    def _run_workcell(self, run: RunDetails) -> None:
        from ..chroma.scene_model import FRUIT_LABELS
        from ..workcell import run_workcell
        from ..nextgen.runtime import is_goal_request, run_goals

        run_id = run.run_id
        steps = 0
        labels = {"push": "推移积木", "stack": "堆叠积木"}

        def check_active():
            if self._stopping.is_set():
                raise RunFailure("interrupted", "服务停止，任务已中断。")
            if self.store.is_cancel_requested(run_id):
                raise RunCancelled()

        def on_stage(skill, jpeg):
            nonlocal steps
            check_active()
            url = self.store.save_frame(run_id, "observation", jpeg).url
            if skill is None:
                event = "observation.updated"
                message = "MuJoCo 工作台已就绪。"
            else:
                steps += skill["steps"]
                event = f"physics.{skill['task']}" if skill["success"] else "physics.stopped"
                state = "完成" if skill["success"] else "停止"
                label = labels.get(skill["task"])
                if label is None:
                    fruit = FRUIT_LABELS[skill["target"].removeprefix("fruit_")]
                    label = f"分拣{fruit}"
                message = f"{label}{state}。"
            self.store.record(run_id, event, message, data={"image_url": url, "control_cycles": steps},
                              changes={"observation_url": url, "control_cycles": steps})

        check_active()
        self.store.record(
            run_id, "plan.generated", "将在同一场景中执行推移、堆叠和分拣。",
            status=RunStatus.RUNNING, data={"task_id": WORKCELL_TASK},
            changes={"task_id": WORKCELL_TASK},
        )
        report = (run_goals(run.instruction, run.config.seed, on_stage=on_stage, check_active=check_active)
                  if is_goal_request(run.instruction) else run_workcell(run.config.seed, on_stage=on_stage, check_active=check_active))
        check_active()
        report_url = self.store.save_report(run_id, report).url
        evaluation = {"success": report["success"], "goals_completed": sum(report["goals"].values()),
                      "goals_total": len(report["goals"])}
        self.store.record(
            run_id, "evaluation.completed", "已检查积木位置、堆叠高度和水果落箱。",
            data={**evaluation, "report_url": report_url},
            changes={"evaluation": evaluation, "report_url": report_url},
        )
        if not report["success"]:
            raise RunFailure("physical_goal_failed", "场景未达到全部目标。请查看物理报告。")
