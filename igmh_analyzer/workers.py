"""Stopping of worker threads without blocking the window."""

from __future__ import annotations

_DETACHED_WORKERS: set = set()


def retire(worker, signals, wait_ms=5000):
    """Cancel *worker*, whose late results in *signals* are ignored from now on.

    A thread that does not end within *wait_ms* runs on by itself and is deleted
    when it ends.
    """
    for signal in signals:
        try:
            signal.disconnect()
        except (RuntimeError, TypeError):
            pass
    worker.requestInterruption()
    if worker.wait(wait_ms):
        worker.deleteLater()
        return
    worker.setParent(None)
    _DETACHED_WORKERS.add(worker)
    worker.finished.connect(lambda w=worker: _DETACHED_WORKERS.discard(w))
    worker.finished.connect(worker.deleteLater)
    if not worker.isRunning():
        _DETACHED_WORKERS.discard(worker)
        worker.deleteLater()
