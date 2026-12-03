from threading import Event, Thread

from worldmind.studio.agent import RunWorker
from worldmind.studio.simulation import MockWorldModel
from worldmind.studio.storage import RunStore


def test_idle_worker_closes_when_shutdown_coincides_with_clearing_a_wakeup(tmp_path, monkeypatch):
    clearing, cleared, resume, signalled, closed = (Event() for _ in range(5))

    class PausedWake(Event):
        def clear(self):
            clearing.set()
            if not resume.wait(5):
                raise TimeoutError("Test did not resume the worker.")
            super().clear()
            cleared.set()

        def set(self):
            super().set()
            signalled.set()

    store = RunStore(tmp_path)
    store.initialize()
    worker = RunWorker(store, MockWorldModel(), batch_delay=0)
    wake = PausedWake()
    monkeypatch.setattr(worker, "_wake", wake)

    def stop_worker():
        worker.close()
        closed.set()

    closer = Thread(target=stop_worker, daemon=True)
    worker.start()
    try:
        assert clearing.wait(5)
        closer.start()
        assert signalled.wait(5)
        resume.set()
        assert closed.wait(1), "The idle worker lost the shutdown wakeup."
    finally:
        resume.set()
        cleared.wait(5)
        wake.set()
        if closer.ident is not None:
            closer.join(5)
