"""Asynchronous orchestration between event recording and durable storage."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
from collections.abc import Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Any
from uuid import UUID

from agentguard.core.exceptions import TraceNotFoundError
from agentguard.core.lifecycle import (
    cancel_run,
    complete_run,
    fail_run,
    timeout_run,
)
from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage.async_protocol import AsyncStorageBackend, WriteBehindStorage
from agentguard.storage.exceptions import (
    StorageClosedError,
    StorageError,
    TransientStorageError,
)
from agentguard.tracing.dispatcher import EventDispatcher
from agentguard.tracing.recorder import TraceRecorder
from agentguard.tracing.service import EventName

_AnyFuture = asyncio.Future[Any] | concurrent.futures.Future[Any]
# The unfinished writes someone waits for, and the future which ends the wait.
_Barrier = tuple[set[_AnyFuture], concurrent.futures.Future[None]]


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    """What ``AsyncTracingService.recover_run`` did.

    ``recovered`` is the number of events stored by it. ``conflicts`` contains
    the sequences under which the storage has another event, and ``rejected``
    those of events that cannot be stored, for example because of their content.
    """

    recovered: int
    conflicts: tuple[int, ...] = ()
    rejected: tuple[int, ...] = ()


@dataclass(slots=True)
class _Writes:
    """The unfinished and failed writes of one run nobody has been told about."""

    pending: set[_AnyFuture] = field(default_factory=set)
    failures: list[Exception] = field(default_factory=list)


class AsyncTracingService:
    """Coordinate recorder acceptance with asynchronous persistence.

    The coroutines correspond to the methods of ``TracingService`` and return
    after the data was stored. ``submit_run`` and ``submit_event`` do not wait:
    ``flush`` waits for them and raises their failures.

    Once an event is recorded it has a sequence, so cancelling ``record_event``
    does not withdraw it. ``flush`` then reports a failure to store it.
    """

    def __init__(self, storage: AsyncStorageBackend, recorder: TraceRecorder) -> None:
        if not inspect.iscoroutinefunction(getattr(storage, "save_event", None)):
            raise TypeError("a synchronous storage backend needs TracingService")
        self._storage = storage
        self._recorder = recorder
        self._writes: dict[UUID, _Writes] = {}
        self._barriers: list[_Barrier] = []
        # Never held while waiting: futures complete in the thread of the storage.
        self._lock = Lock()

    async def start_run(self, run: AgentRun) -> None:
        """Persist a run before any events are accepted for it."""
        await self._store(run.id, self._storage.save_run(run))

    async def record_event(self, event: TraceEvent) -> TraceEvent:
        """Record and then persist an event with its assigned sequence."""
        recorded = self._recorder.record(event)
        await self._store(recorded.run_id, self._storage.save_event(recorded))
        return recorded

    async def complete_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Complete and persist a running agent run."""
        return await self._save(complete_run(run, timestamp=timestamp))

    async def fail_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Fail and persist a running agent run."""
        return await self._save(fail_run(run, timestamp=timestamp))

    async def cancel_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Cancel and persist a running agent run."""
        return await self._save(cancel_run(run, timestamp=timestamp))

    async def timeout_run(self, run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
        """Time out and persist a running agent run."""
        return await self._save(timeout_run(run, timestamp=timestamp))

    async def get_run(self, run_id: UUID) -> AgentRun:
        """Retrieve a persisted run snapshot."""
        return await self._storage.get_run(run_id)

    async def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        """Retrieve persisted events for a run."""
        return await self._storage.get_events(run_id)

    async def get_trace(self, run_id: UUID) -> Trace:
        """Retrieve a persisted trace snapshot."""
        return await self._storage.get_trace(run_id)

    def get_live_trace(self, run_id: UUID) -> Trace:
        """Retrieve the current in-memory recorder snapshot."""
        return self._recorder.get_trace(run_id)

    def register_event_handler(self, dispatcher: EventDispatcher, event_type: EventName) -> None:
        """Register ``record_event``; the events need ``dispatch_async``."""
        dispatcher.register(event_type, self.record_event)

    @property
    def supports_submission(self) -> bool:
        """Return whether the storage implements ``WriteBehindStorage``."""
        return isinstance(self._storage, WriteBehindStorage)

    def submit_run(self, run: AgentRun) -> None:
        """Persist a run without waiting. Can be called from any thread."""
        self._track(run.id, self._write_behind().submit_run(run))

    def submit_event(self, event: TraceEvent) -> TraceEvent:
        """Record an event and persist it without waiting, from any thread.

        If this raises a storage error, the event is recorded but not stored,
        and ``recover_run`` can store it.
        """
        storage = self._write_behind()
        recorded = self._recorder.record(event)
        self._track(recorded.run_id, storage.submit_event(recorded))
        return recorded

    async def flush(self, run_id: UUID | None = None) -> None:
        """Wait for the submitted writes of one run, or of all runs.

        Raises:
            ExceptionGroup: With the failures that were not raised before.
        """
        failures = await self.settle(run_id)
        if failures:
            raise ExceptionGroup("trace data was not stored", failures)

    async def settle(self, run_id: UUID | None = None) -> list[Exception]:
        """Wait like ``flush``, but return the failures instead of raising them."""
        await self._wait(run_id)
        return self._take_failures(run_id)

    def settle_blocking(self, run_id: UUID | None = None) -> list[Exception]:
        """Block the calling thread until the submitted writes are finished.

        For synchronous code which submits its writes. A write whose coroutine
        was cancelled may need the event loop, which must not be blocked then.
        """
        self._barrier(run_id).result()
        return self._take_failures(run_id)

    async def recover_run(self, run: AgentRun) -> RecoveryResult:
        """Store ``run`` as given, and its recorded events which are missing.

        Use it after failures to store events, in the process that recorded
        them. It can be repeated.
        """
        await self._wait(run.id)
        await self._storage.save_run(run)
        try:
            recorded = self._recorder.get_events(run.id)
        except TraceNotFoundError:
            recorded = ()
        stored = {event.sequence: event.id for event in await self._storage.get_events(run.id)}
        missing = [event for event in recorded if event.sequence not in stored]
        rejected = await self._store_missing(missing)
        self._take_failures(run.id)
        return RecoveryResult(
            recovered=len(missing) - len(rejected),
            conflicts=tuple(
                event.sequence
                for event in recorded
                if stored.get(event.sequence, event.id) != event.id
            ),
            rejected=rejected,
        )

    async def _store_missing(self, events: list[TraceEvent]) -> tuple[int, ...]:
        """Store events, and return the sequences of those which cannot be stored."""
        if not events:
            return ()
        try:
            await self._storage.save_events(events)
            return ()
        except (TransientStorageError, StorageClosedError):
            raise
        except StorageError:
            pass  # At least one of them is invalid, which must not cost the others.
        rejected = []
        for event in events:
            try:
                await self._storage.save_event(event)
            except (TransientStorageError, StorageClosedError):
                raise
            except StorageError:
                rejected.append(event.sequence)
        return tuple(rejected)

    async def _save(self, run: AgentRun) -> AgentRun:
        await self._store(run.id, self._storage.save_run(run))
        return run

    async def _store(self, run_id: UUID, write: Coroutine[Any, Any, None]) -> None:
        """Await a write that continues if the caller is cancelled."""
        task = asyncio.ensure_future(write)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            self._track(run_id, task)
            raise

    def _write_behind(self) -> WriteBehindStorage:
        if not isinstance(self._storage, WriteBehindStorage):
            raise TypeError(f"{type(self._storage).__name__} does not support submitting writes")
        return self._storage

    def _track(self, run_id: UUID, future: _AnyFuture) -> None:
        with self._lock:
            self._writes.setdefault(run_id, _Writes()).pending.add(future)
        future.add_done_callback(lambda done: self._on_done(run_id, done))

    def _on_done(self, run_id: UUID, future: _AnyFuture) -> None:
        error = None if future.cancelled() else future.exception()
        if future.cancelled() or not isinstance(error, Exception | None):
            error = StorageError("the write was interrupted")
        finished = []
        with self._lock:
            writes = self._writes[run_id]
            writes.pending.discard(future)
            if error is not None:
                writes.failures.append(error)
            self._forget_if_done(run_id, writes)
            for barrier in self._barriers[:]:
                barrier[0].discard(future)
                if not barrier[0]:
                    self._barriers.remove(barrier)
                    finished.append(barrier[1])
        for waiter in finished:
            waiter.set_result(None)

    def _barrier(self, run_id: UUID | None) -> concurrent.futures.Future[None]:
        """Return a future for the end of the writes submitted so far.

        It completes after their failures were noted, unlike their own futures.
        """
        waiter: concurrent.futures.Future[None] = concurrent.futures.Future()
        with self._lock:
            if run_id is None:
                pending = {each for writes in self._writes.values() for each in writes.pending}
            else:
                writes = self._writes.get(run_id)
                pending = set(writes.pending) if writes else set()
            if pending:
                self._barriers.append((pending, waiter))
                return waiter
        waiter.set_result(None)
        return waiter

    async def _wait(self, run_id: UUID | None) -> None:
        # Shielded, because cancelling the wrapper would cancel the barrier.
        await asyncio.shield(asyncio.wrap_future(self._barrier(run_id)))

    def _take_failures(self, run_id: UUID | None) -> list[Exception]:
        with self._lock:
            failures = []
            for each in list(self._writes) if run_id is None else [run_id]:
                writes = self._writes.get(each)
                if writes is not None:
                    failures += writes.failures
                    writes.failures = []
                    self._forget_if_done(each, writes)
        return failures

    def _forget_if_done(self, run_id: UUID, writes: _Writes) -> None:
        if not writes.pending and not writes.failures:
            self._writes.pop(run_id, None)
