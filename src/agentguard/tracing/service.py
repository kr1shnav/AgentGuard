"""Orchestration between event recording and durable storage."""

from __future__ import annotations

import inspect
from datetime import datetime
from uuid import UUID

from agentguard.core.enums import EventType
from agentguard.core.lifecycle import (
    cancel_run,
    complete_run,
    fail_run,
    timeout_run,
)
from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage.protocol import StorageBackend
from agentguard.tracing.dispatcher import EventDispatcher
from agentguard.tracing.recorder import TraceRecorder

EventName = str | EventType


class TracingService:
    """Coordinate recorder acceptance with persistence of the accepted data.

    The service records an event first, then persists the exact sequenced event
    returned by the recorder. Storage failures are intentionally propagated;
    no automatic retry or sequence reassignment is performed.
    """

    def __init__(self, storage: StorageBackend, recorder: TraceRecorder) -> None:
        if inspect.iscoroutinefunction(getattr(storage, "save_event", None)):
            # Its coroutines would never run, and every record would be lost.
            raise TypeError("an asynchronous storage backend needs AsyncTracingService")
        self._storage = storage
        self._recorder = recorder

    def start_run(self, run: AgentRun) -> None:
        """Persist a run before any events are accepted for it."""
        self._storage.save_run(run)

    def record_event(self, event: TraceEvent) -> TraceEvent:
        """Record and then persist an event with its assigned sequence."""
        recorded = self._recorder.record(event)
        self._storage.save_event(recorded)
        return recorded

    def complete_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Complete and persist a running agent run."""
        updated = complete_run(run, timestamp=timestamp)
        self._storage.save_run(updated)
        return updated

    def fail_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Fail and persist a running agent run."""
        updated = fail_run(run, timestamp=timestamp)
        self._storage.save_run(updated)
        return updated

    def cancel_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Cancel and persist a running agent run."""
        updated = cancel_run(run, timestamp=timestamp)
        self._storage.save_run(updated)
        return updated

    def timeout_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Time out and persist a running agent run."""
        updated = timeout_run(run, timestamp=timestamp)
        self._storage.save_run(updated)
        return updated

    def get_run(self, run_id: UUID) -> AgentRun:
        """Retrieve a persisted run snapshot."""
        return self._storage.get_run(run_id)

    def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        """Retrieve persisted events for a run."""
        return self._storage.get_events(run_id)

    def get_trace(self, run_id: UUID) -> Trace:
        """Retrieve a persisted trace snapshot."""
        return self._storage.get_trace(run_id)

    def get_live_trace(self, run_id: UUID) -> Trace:
        """Retrieve the current in-memory recorder snapshot."""
        return self._recorder.get_trace(run_id)

    def register_event_handler(self, dispatcher: EventDispatcher, event_type: EventName) -> None:
        """Register this service's event handler with an optional dispatcher.

        Registration is explicit because the dispatcher routes by event type
        and does not transform a handler's returned event for later handlers.
        """
        dispatcher.register(event_type, self.record_event)
