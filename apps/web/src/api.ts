export type RunStatus = "pending" | "planning" | "running" | "replanning" | "success" | "failed" | "cancelled";

export interface Task {
  id: string;
  label: string;
  description: string;
  instruction: string;
  preview_url: string;
  environment: "mock" | "mujoco";
}

export interface RunConfig {
  seed: number;
  execution_horizon: number;
  max_control_cycles: number;
  max_retries: number;
}

export interface Evaluation {
  success: boolean;
  goals_completed: number;
  goals_total: number;
}

export interface Run {
  run_id: string;
  instruction: string;
  status: RunStatus;
  environment: "mock" | "mujoco";
  config: RunConfig;
  task_id: string | null;
  last_sequence: number;
  observation_url: string | null;
  prediction_url: string | null;
  report_url: string | null;
  inference_time_ms: number | null;
  control_cycles: number;
  retry_count: number;
  cancel_requested: boolean;
  updated_at: string;
  evaluation: Evaluation | null;
  error: { code: string; message: string } | null;
}

export interface RunEvent {
  run_id: string;
  sequence: number;
  type: string;
  status: RunStatus;
  created_at: string;
  data: {
    message: string;
    task_id?: string;
    image_url?: string;
    prediction_url?: string | null;
    report_url?: string;
    inference_time_ms?: number;
    control_cycles?: number;
    retry_count?: number;
    error_code?: string;
    success?: boolean;
    goals_completed?: number;
    goals_total?: number;
  };
}

export function isTerminal(status: RunStatus): boolean {
  return status === "success" || status === "failed" || status === "cancelled";
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const fallback = response.status === 422 ? "请检查指令和运行参数。" : "请求失败。请检查本地服务。";
    const body = await response.json().catch(() => null) as { detail?: unknown } | null;
    throw new ApiError(typeof body?.detail === "string" ? body.detail : fallback, response.status);
  }
  return response.json() as Promise<T>;
}

export const getTasks = () => request<{ tasks: Task[] }>("/api/v1/tasks");
export const getModel = () => request<{ device: string; ready: boolean }>("/api/v1/models/status");
export const getRun = (id: string) => request<Run>("/api/v1/runs/" + id);
export const getEvents = (id: string, after: number) =>
  request<{ events: RunEvent[] }>("/api/v1/runs/" + id + "/events?after=" + after);

export function createRun(instruction: string, seed: number, horizon: number) {
  return request<{ run_id: string; status: RunStatus }>("/api/v1/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ instruction, config: { seed, execution_horizon: horizon } }),
  });
}

export function cancelRun(id: string) {
  return request<Run>("/api/v1/runs/" + id + "/cancel", { method: "POST" });
}
