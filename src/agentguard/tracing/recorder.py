"""In-memory recording of normalized trace events."""

from __future__ import annotations

from collections.abc import Iterable
from threading import RLock
from typing import TypeAlias
from uuid import UUID

from agentguard.core.exceptions import TraceNotFoundError
from agentguard.core.models import Trace, TraceEvent

RunId: TypeAlias = UUID


class TraceRecorder:
    """Record normalized events in isolated, in-memory run histories."""

    def __init__(self) -> None:
        self._events: dict[RunId, list[TraceEvent]] = {}
        self._lock = RLock()

    def record(self, event: TraceEvent) -> TraceEvent:
        """Record an event and return its validated recorder-assigned copy."""
        with self._lock:
            history = self._events.setdefault(event.run_id, [])
            data = event.model_dump()
            data["sequence"] = len(history) + 1
            recorded = TraceEvent.model_validate(data)
            history.append(recorded)
            return recorded

    def get_events(self, run_id: RunId) -> tuple[TraceEvent, ...]:
        """Return an immutable snapshot of a run's recorded events."""
        with self._lock:
            return tuple(self._history(run_id))

    def get_trace(self, run_id: RunId) -> Trace:
        """Return a trace snapshot containing the run's recorded events."""
        with self._lock:
            events = self._history(run_id)
            return Trace(run_id=run_id, events=list(events))

    def run_ids(self) -> tuple[RunId, ...]:
        """Return known run IDs in first-recorded order."""
        with self._lock:
            return tuple(self._events)

    def has_run(self, run_id: RunId) -> bool:
        """Return whether the run has recorded events."""
        with self._lock:
            return run_id in self._events

    def clear_run(self, run_id: RunId) -> None:
        """Remove one run's recorded history, if present."""
        with self._lock:
            self._events.pop(run_id, None)

    def clear(self) -> None:
        """Remove all recorded histories."""
        with self._lock:
            self._events.clear()

    def _history(self, run_id: RunId) -> Iterable[TraceEvent]:
        try:
            return self._events[run_id]
        except KeyError as exc:
            raise TraceNotFoundError(f"no recorded history for run {run_id}") from exc
