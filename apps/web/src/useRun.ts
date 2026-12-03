import { useEffect, useRef, useState } from "react";
import { ApiError, cancelRun, createRun, getEvents, getRun, isTerminal } from "./api";
import type { Run, RunEvent } from "./api";

const storedRunKey = "worldmind.last-run";

function loadRunId() {
  try {
    const value = localStorage.getItem(storedRunKey);
    return value && /^run_[a-f0-9]{32}$/.test(value) ? value : null;
  } catch {
    return null;
  }
}

function storeRunId(id: string | null) {
  try {
    if (id === null) {
      localStorage.removeItem(storedRunKey);
    } else {
      localStorage.setItem(storedRunKey, id);
    }
  } catch {
    // The current run remains available if the browser disables local storage.
  }
}

function updateRun(run: Run, event: RunEvent): Run {
  if (event.sequence <= run.last_sequence) return run;

  const { data } = event;
  const updated: Run = {
    ...run,
    status: event.status,
    last_sequence: event.sequence,
    updated_at: event.created_at,
    task_id: data.task_id ?? run.task_id,
    observation_url: data.image_url ?? run.observation_url,
    report_url: data.report_url ?? run.report_url,
    control_cycles: data.control_cycles ?? run.control_cycles,
    retry_count: data.retry_count ?? run.retry_count,
    inference_time_ms: data.inference_time_ms ?? run.inference_time_ms,
  };
  if (data.prediction_url !== undefined) updated.prediction_url = data.prediction_url;
  if (event.type === "task.cancellation_requested" || event.type === "task.cancelled") {
    updated.cancel_requested = true;
  }
  if (data.success !== undefined && data.goals_completed !== undefined && data.goals_total !== undefined) {
    updated.evaluation = {
      success: data.success,
      goals_completed: data.goals_completed,
      goals_total: data.goals_total,
    };
  }
  if (data.error_code) updated.error = { code: data.error_code, message: data.message };
  return updated;
}

export type Connection = "idle" | "connecting" | "live" | "reconnecting" | "synced";

export function useRun() {
  const [id, setId] = useState(loadRunId);
  const trackedId = useRef(id);
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [connection, setConnection] = useState<Connection>("idle");
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState("");

  function track(nextId: string | null) {
    trackedId.current = nextId;
    storeRunId(nextId);
    setId(nextId);
  }

  useEffect(() => {
    if (!id) return;
    const runId = id;
    let disposed = false;
    let sequence = 0;
    let completed = false;
    let socket: WebSocket | undefined;
    let retryTimer: number | undefined;

    function isCurrent() {
      return !disposed && trackedId.current === runId;
    }

    function accept(batch: RunEvent[]) {
      const next: RunEvent[] = [];
      for (const event of batch) {
        if (event.run_id !== runId || event.sequence <= sequence) continue;
        sequence = event.sequence;
        completed = isTerminal(event.status);
        next.push(event);
      }
      if (!next.length) return;
      setEvents((previous) => [...previous, ...next]);
      setRun((previous) => previous?.run_id === runId ? next.reduce(updateRun, previous) : previous);
    }

    function reconnect() {
      if (!isCurrent()) return;
      setConnection("reconnecting");
      retryTimer = window.setTimeout(() => void connect(), 850);
    }

    async function connect() {
      try {
        const latest = await getRun(runId);
        if (!isCurrent()) return;
        setRun((previous) => previous?.run_id === runId && previous.last_sequence > latest.last_sequence ? previous : latest);
        const history = await getEvents(runId, sequence);
        if (!isCurrent()) return;
        accept(history.events);

        if (completed || (isTerminal(latest.status) && sequence >= latest.last_sequence)) {
          setConnection("synced");
          return;
        }

        const url = new URL("/ws/runs/" + runId, window.location.href);
        url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        url.searchParams.set("after", String(sequence));
        socket = new WebSocket(url);
        socket.onopen = () => {
          if (isCurrent()) setConnection("live");
        };
        socket.onmessage = (message) => {
          if (isCurrent()) accept([JSON.parse(String(message.data)) as RunEvent]);
        };
        socket.onclose = () => {
          if (!isCurrent()) return;
          if (completed) setConnection("synced");
          else reconnect();
        };
      } catch (failure) {
        if (!isCurrent()) return;
        if (failure instanceof ApiError && failure.status === 404) {
          track(null);
          setRun(null);
          setEvents([]);
          setConnection("idle");
          setError("上次运行已不可用。请选择任务并重新运行。");
        } else {
          reconnect();
        }
      }
    }

    setConnection("connecting");
    void connect();
    return () => {
      disposed = true;
      window.clearTimeout(retryTimer);
      if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
    };
  }, [id]);

  async function start(instruction: string, seed: number, horizon: number) {
    setError("");
    setSubmitting(true);
    try {
      const accepted = await createRun(instruction, seed, horizon);
      track(accepted.run_id);
      setRun(null);
      setEvents([]);
      setCancelling(false);
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : "无法连接本地服务。");
    } finally {
      setSubmitting(false);
    }
  }

  async function stop() {
    const stoppingId = trackedId.current;
    if (!stoppingId) return;
    setError("");
    setCancelling(true);
    try {
      const details = await cancelRun(stoppingId);
      setRun((previous) => {
        if (trackedId.current !== stoppingId) return previous;
        return previous && previous.last_sequence > details.last_sequence ? previous : details;
      });
    } catch (failure) {
      if (trackedId.current === stoppingId) {
        setError(failure instanceof ApiError ? failure.message : "停止请求未送达。请重试。");
      }
    } finally {
      if (trackedId.current === stoppingId) setCancelling(false);
    }
  }

  function clear() {
    track(null);
    setRun(null);
    setEvents([]);
    setConnection("idle");
    setCancelling(false);
    setError("");
  }

  return {
    id, run, events, connection, submitting, cancelling, error, start, stop, clear,
    busy: submitting || (!!id && (!run || !isTerminal(run.status))),
  };
}
