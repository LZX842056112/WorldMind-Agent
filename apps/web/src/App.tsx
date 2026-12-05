import { useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { getModel, getTasks } from "./api";
import type { RunEvent, RunStatus, Task } from "./api";
import { useRun } from "./useRun";
import type { Connection } from "./useRun";

const statusLabels: Record<RunStatus, string> = {
  pending: "排队中",
  planning: "规划中",
  running: "执行中",
  replanning: "重规划中",
  success: "执行成功",
  failed: "执行失败",
  cancelled: "已停止",
};

const connectionLabels: Record<Connection, string> = {
  idle: "等待任务",
  connecting: "正在读取",
  live: "实时连接",
  reconnecting: "正在重连",
  synced: "记录已同步",
};

const phases = [
  { name: "规划", completed: "plan.generated", events: ["task.planning", "plan.generated", "task.replanning"] },
  { name: "感知", completed: "observation.updated", events: ["environment.ready", "observation.updated"] },
  { name: "推理", completed: "inference.completed", events: ["inference.started", "inference.completed", "action.rejected"] },
  { name: "执行", completed: "action.executed", events: ["action.executed"] },
  { name: "评估", completed: "evaluation.completed", events: ["evaluation.completed", "task.completed"] },
];

const physicsPhases = [
  { name: "规划", completed: "plan.generated", events: ["task.planning", "plan.generated"] },
  { name: "推移", completed: "physics.push", events: ["physics.push"] },
  { name: "堆叠", completed: "physics.stack", events: ["physics.stack"] },
  { name: "分拣", completed: "physics.sort", events: ["physics.sort"] },
  { name: "验收", completed: "evaluation.completed", events: ["evaluation.completed", "task.completed"] },
];

const eventLabels: Record<string, string> = {
  "task.created": "排队",
  "task.planning": "规划",
  "plan.generated": "规划",
  "environment.ready": "场景",
  "observation.updated": "感知",
  "inference.started": "推理",
  "inference.completed": "推理",
  "action.rejected": "校验",
  "action.executed": "执行",
  "physics.push": "推移",
  "physics.stack": "堆叠",
  "physics.sort": "分拣",
  "physics.stopped": "停止",
  "evaluation.completed": "评估",
  "task.replanning": "重规划",
  "task.completed": "完成",
  "task.failed": "失败",
  "task.cancelled": "停止",
  "task.cancellation_requested": "停止",
};

const clock = new Intl.DateTimeFormat("zh-CN", {
  hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});

function Camera({
  title, label, source, prediction = false, waiting,
}: {
  title: string; label: string; source?: string | null; prediction?: boolean; waiting: string;
}) {
  return (
    <figure className={"camera" + (prediction ? " camera-prediction" : "")}>
      <figcaption>
        <span className="camera-name"><span className="camera-mark" />{title}</span>
        <span className="camera-label">{label}</span>
      </figcaption>
      <div className="camera-frame">
        {source
          ? <img src={source} alt={prediction ? "模型预测画面" : "仿真观测画面"} />
          : <div className="camera-empty"><span className="focus-mark" aria-hidden="true" /><span>{waiting}</span></div>}
      </div>
    </figure>
  );
}

function Metric({ label, children }: { label: string; children: ReactNode }) {
  return <div className="metric"><dt>{label}</dt><dd>{children}</dd></div>;
}

function Workflow({ events, status, physical }: {
  events: RunEvent[]; status?: RunStatus; physical: boolean;
}) {
  const steps = physical ? physicsPhases : phases;
  const seen = new Set(events.map((event) => event.type));
  let current = -1;
  for (let index = events.length - 1; index >= 0 && current < 0; index--) {
    current = steps.findIndex((phase) => phase.events.includes(events[index].type));
  }
  const active = status === "planning" || status === "running" || status === "replanning";
  return (
    <section className="panel workflow" aria-labelledby="workflow-title">
      <div className="panel-heading">
        <h2 id="workflow-title">执行流程</h2>
      </div>
      <ol className="phases">
        {steps.map((phase, index) => {
          const isCurrent = current === index && active;
          const done = seen.has(phase.completed) && !isCurrent;
          return (
            <li key={phase.name} className={isCurrent ? "phase active" : done ? "phase done" : "phase"}
              aria-current={isCurrent ? "step" : undefined}>
              <span className="phase-dot" aria-hidden="true">{done ? "✓" : ""}</span>
              <span>{phase.name}</span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function EventLog({ events, connection }: { events: RunEvent[]; connection: Connection }) {
  const scroll = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [events.length]);

  return (
    <section className="panel event-panel" aria-labelledby="events-title">
      <div className="panel-heading">
        <h2 id="events-title">执行日志</h2>
        <span className={"feed-status " + connection}><span className="signal-dot" />{connectionLabels[connection]}</span>
      </div>
      <div ref={scroll} className="event-log" role="log" aria-label="执行日志" tabIndex={0}>
        {events.length
          ? <ol>{events.map((event) => (
            <li key={event.sequence} className={event.type === "task.failed" || event.type === "action.rejected" ? "event-fault" : ""}>
              <time dateTime={event.created_at}>{clock.format(new Date(event.created_at))}</time>
              <span className="event-kind">{eventLabels[event.type] ?? event.type}</span>
              <span>{event.data.message}</span>
            </li>
          ))}</ol>
          : <p className="event-empty">运行任务后，日志会显示在这里。</p>}
      </div>
    </section>
  );
}

export function App() {
  const {
    id, run, events, connection, busy, submitting, cancelling, error,
    start, stop, clear,
  } = useRun();
  const [tasks, setTasks] = useState<Task[]>([]);
  const [modelReady, setModelReady] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);
  const [selected, setSelected] = useState("unified_workcell");
  const [instruction, setInstruction] = useState("");
  const [seed, setSeed] = useState("42");
  const [horizon, setHorizon] = useState("12");
  const populatedRun = useRef<string | null>(null);

  useEffect(() => {
    let obsolete = false;
    Promise.all([getTasks(), getModel()])
      .then(([catalog, model]) => {
        if (obsolete) return;
        setTasks(catalog.tasks);
        setInstruction((value) => value || catalog.tasks[0]?.instruction || "");
        setModelReady(model.ready);
        setLoadError(model.ready ? "" : "任务执行器尚未就绪。");
      })
      .catch(() => {
        if (obsolete) return;
        setModelReady(false);
        setLoadError("无法连接本地服务。请确认后端已启动。");
      });
    return () => { obsolete = true; };
  }, [reloadKey]);

  useEffect(() => {
    if (!run || populatedRun.current === run.run_id) return;
    populatedRun.current = run.run_id;
    setInstruction(run.instruction);
    setSeed(String(run.config.seed));
    setHorizon(String(run.config.execution_horizon));
  }, [run]);

  const task = tasks.find((item) => item.id === selected) ?? tasks[0];
  const sceneTask = tasks.find((item) => item.id === run?.task_id) ?? task;
  const status = run?.status;
  const observation = run?.observation_url ?? sceneTask?.preview_url;
  const physical = (run?.environment ?? sceneTask?.environment) === "mujoco";
  const initialFrame = events.find((event) => event.type === "observation.updated")?.data.image_url;
  const stopping = cancelling || (busy && run?.cancel_requested);

  function chooseTask(taskId: string) {
    const chosen = tasks.find((candidate) => candidate.id === taskId);
    if (!chosen) return;
    setSelected(chosen.id);
    setInstruction(chosen.instruction);
    clear();
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (modelReady && !busy && instruction.trim()) void start(instruction.trim(), Number(seed), Number(horizon));
  }

  return (
    <>
      <header className="masthead">
        <div className="masthead-inner">
          <div className="brand"><span className="brand-mark" aria-hidden="true" /><span>KineWeave <span>Studio</span></span></div>
          <div className="header-status">
            <span className={"service-status" + (modelReady ? " ready" : "")}>
              <span className="signal-dot" />{modelReady ? "服务就绪" : loadError ? "服务未连接" : "正在连接"}
            </span>
            <span className="mode-label">{physical ? "MuJoCo" : "演示仿真"}</span>
          </div>
        </div>
      </header>

      <main className="shell">
        <div className="workspace-heading">
          <h1>仿真工作台</h1>
          <span className="run-reference">
            <span>运行编号</span>
            <code title={id ?? undefined}>{id ? id.slice(4, 12).toUpperCase() : "—"}</code>
          </span>
        </div>

        <div className="workspace">
          <section className="panel task-panel" aria-labelledby="task-title">
            <div className="panel-heading">
              <h2 id="task-title">任务控制</h2>
              <span className="subtle-label">CPU</span>
            </div>
            <form onSubmit={submit} className="task-form">
              <div className="field">
                <label htmlFor="task-catalog">任务目录</label>
                <select id="task-catalog" value={sceneTask?.id ?? ""} disabled={busy || !tasks.length}
                  onChange={(event) => chooseTask(event.target.value)}>
                  {!tasks.length && <option value="">{loadError ? "目录不可用" : "正在读取任务"}</option>}
                  {tasks.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                </select>
              </div>
              <div className="field">
                <label htmlFor="instruction">任务指令</label>
                <textarea id="instruction" rows={3} maxLength={500} required value={instruction} disabled={busy}
                  onChange={(event) => setInstruction(event.target.value)} />
              </div>
              <div className={physical ? "parameter-row single" : "parameter-row"}>
                <div className="field">
                  <label htmlFor="seed">随机种子</label>
                  <input id="seed" type="number" min={0} max={4294967295} required value={seed} disabled={busy}
                    onChange={(event) => setSeed(event.target.value)} />
                </div>
                {!physical && <div className="field">
                  <label htmlFor="horizon">每轮执行步数</label>
                  <input id="horizon" type="number" min={1} max={48} required value={horizon} disabled={busy}
                    onChange={(event) => setHorizon(event.target.value)} />
                </div>}
              </div>
              <div className="actions">
                <button type="submit" className="button-primary" disabled={!modelReady || busy || !instruction.trim()}>
                  <span className="play-icon" aria-hidden="true" />{submitting ? "正在提交" : "运行任务"}
                </button>
                <button type="button" className="button-secondary" disabled={!id || !busy || !!stopping || submitting}
                  onClick={() => void stop()}>
                  <span className="stop-icon" aria-hidden="true" />{stopping ? "正在停止" : "停止"}
                </button>
              </div>
              {loadError && <p className="form-alert" role="alert">
                {loadError} <button type="button" className="retry-link" onClick={() => setReloadKey((count) => count + 1)}>重试连接</button>
              </p>}
              {!loadError && (error || run?.error) && <p className="form-alert" role="alert">{error || run?.error?.message}</p>}
            </form>
          </section>

          <section className="panel simulation-panel" aria-labelledby="scene-title">
            <div className="panel-heading">
              <h2 id="scene-title">仿真视图</h2>
              <span className={"run-status " + (status ?? "idle")} role="status" aria-label="运行状态">
                <span className="signal-dot" />{status ? statusLabels[status] : id ? "载入运行" : "待运行"}
              </span>
            </div>
            <div className="camera-grid">
              <Camera title="仿真观测" label={run?.observation_url ? "当前帧" : "初始场景"}
                source={observation} waiting="等待场景画面" />
              {physical
                ? <Camera title="初始画面" label="MuJoCo" source={initialFrame}
                    waiting="运行任务后显示起始画面" />
                : <Camera title="预测预览" label="模拟模型" prediction source={run?.prediction_url}
                    waiting="运行任务后生成预测画面" />}
            </div>
            <dl className="metrics">
              <Metric label="场景目标">{run?.evaluation
                ? <>{run.evaluation.goals_completed}<span className="metric-divider">/</span>{run.evaluation.goals_total}</>
                : "—"}</Metric>
              <Metric label={physical ? "控制步数" : "控制轮次"}>{run ? run.control_cycles : "—"}</Metric>
              {physical
                ? <Metric label="物理报告">{run?.report_url
                    ? <a href={run.report_url} target="_blank" rel="noreferrer">查看报告</a> : "—"}</Metric>
                : <>
                    <Metric label="模拟推理耗时">{run?.inference_time_ms == null
                      ? "—" : <>{run.inference_time_ms}<span className="metric-unit">ms</span></>}</Metric>
                    <Metric label="重规划次数">{run ? run.retry_count : "—"}</Metric>
                  </>}
            </dl>
          </section>
        </div>
        <div className="details-grid">
          <Workflow events={events} status={status} physical={physical} />
          <EventLog events={events} connection={connection} />
        </div>
      </main>
    </>
  );
}
