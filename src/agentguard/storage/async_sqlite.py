"""Asynchronous SQLite implementation of the AgentGuard storage contract."""

from __future__ import annotations

import asyncio
import math
import weakref
from collections.abc import AsyncIterator, Callable, Iterable
from concurrent.futures import Future
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from sqlalchemy.engine import make_url

from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage._worker import Job, StorageStats, StorageWorker
from agentguard.storage.exceptions import StorageError
from agentguard.storage.query import RunPage, RunQuery
from agentguard.storage.retry import RetryPolicy
from agentguard.storage.sqlite import SQLiteStorageBackend, _Write


class AsyncSQLiteStorageBackend:
    """Persist runs and events in SQLite without blocking the event loop.

    One thread executes all operations in order, and commits adjacent writes
    together. The backend can be used from several event loops and threads,
    and shares database files with :class:`SQLiteStorageBackend`.

    Args:
        database: A path, a ``sqlite://`` URL, or ``":memory:"``.
        capacity: Number of pending runs and events at which ``submit_event`` and
            ``submit_run`` wait. Awaited writes count but are never refused.
        batch_size: Largest number of records in one transaction, unless one
            call of ``save_events`` has more.
        overflow: ``"block"`` lets ``submit_event`` wait for space, and
            ``"raise"`` lets it raise ``StorageQueueFullError``.
        retry: Repetition of operations while the database is locked.
        busy_timeout: Time in seconds for which SQLite itself waits for a lock
            in each attempt. ``None`` leaves this to the database URL.
    """

    def __init__(
        self,
        database: str | Path = ":memory:",
        *,
        capacity: int = 1000,
        batch_size: int = 100,
        overflow: Literal["block", "raise"] = "block",
        retry: RetryPolicy = RetryPolicy(),
        busy_timeout: float | None = 1.0,
    ) -> None:
        for name, value in (("capacity", capacity), ("batch_size", batch_size)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(retry, RetryPolicy):
            raise TypeError("retry must be a RetryPolicy")
        if overflow not in ("block", "raise"):
            raise ValueError("overflow must be 'block' or 'raise'")
        if busy_timeout is not None and not 0 <= busy_timeout < math.inf:
            raise ValueError("busy_timeout must be finite and not negative")
        # The database is opened later, but a mistake or a relative path
        # should not depend on when this happens.
        location = str(database)
        if location.startswith("sqlite://"):
            make_url(location)
        elif location != ":memory:":
            location = str(Path(location).absolute())
        self._worker = StorageWorker(
            partial(SQLiteStorageBackend, location, busy_timeout=busy_timeout),
            capacity=capacity,
            batch_size=batch_size,
            block=overflow == "block",
            retry=retry,
        )
        weakref.finalize(self, self._worker.abandon).atexit = False

    @property
    def closed(self) -> bool:
        """Whether new operations are refused because the backend was closed."""
        return self._worker.closed

    @property
    def stats(self) -> StorageStats:
        """A snapshot of the counters."""
        return self._worker.stats

    async def open(self) -> None:
        """Open the database now rather than with the first operation."""
        await self._execute(lambda storage: None)

    async def __aenter__(self) -> AsyncSQLiteStorageBackend:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def save_run(self, run: AgentRun) -> None:
        """Insert or update a run, and return when it is committed."""
        await self._wait(_run_job(run))

    async def save_event(self, event: TraceEvent) -> None:
        """Insert one event, and return when it is committed."""
        await self._wait(_event_job(event))

    async def save_events(self, events: Iterable[TraceEvent]) -> None:
        """Insert events in one transaction: all of them, or none."""
        message = "failed to save events"
        rows = _rows(message, SQLiteStorageBackend._event_values, events)
        failure = f"{message}: {len(rows)}, the first is {rows[0]['id']}" if rows else message
        await self._wait(Job(_Write(message, (), rows), failure=failure))

    def submit_run(self, run: AgentRun) -> Future[None]:
        """Submit a run from any thread. If the queue is full, wait for space."""
        return self._worker.submit(_run_job(run), limited=True)

    def submit_event(self, event: TraceEvent) -> Future[None]:
        """Submit an event from any thread. If the queue is full, wait or raise.

        Callbacks of the future run in the storage thread, or in the closing
        one if a timeout expires. Submitting there raises instead of waiting.
        """
        return self._worker.submit(_event_job(event), limited=True)

    async def get_run(self, run_id: UUID) -> AgentRun:
        """Return a newly materialized run snapshot."""
        return await self._execute(lambda storage: storage.get_run(run_id))

    async def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        """Return events in deterministic recorder sequence order."""
        return await self._execute(lambda storage: storage.get_events(run_id))

    async def get_trace(self, run_id: UUID) -> Trace:
        """Return a trace projection containing the run's events."""
        return await self._execute(lambda storage: storage.get_trace(run_id))

    async def list_run_ids(self) -> tuple[UUID, ...]:
        """Return all stored run IDs in deterministic order."""
        return await self._execute(lambda storage: storage.list_run_ids())

    async def query_runs(self, query: RunQuery) -> RunPage:
        """Return one page of matching runs."""
        return await self._execute(lambda storage: storage.query_runs(query))

    def iter_events(
        self, run_id: UUID, *, after_sequence: int = -1, batch_size: int = 500
    ) -> AsyncIterator[TraceEvent]:
        """Iterate over events in batches, between which other operations run.

        An unknown run raises ``StorageNotFoundError`` at the first iteration.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return self._iter_events(run_id, after_sequence, batch_size)

    async def _iter_events(
        self, run_id: UUID, after_sequence: int, batch_size: int
    ) -> AsyncIterator[TraceEvent]:
        while True:
            events = await self._execute(
                partial(_read_batch, run_id=run_id, after=after_sequence, size=batch_size)
            )
            for event in events:
                yield event
            if len(events) < batch_size:
                return
            after_sequence = events[-1].sequence

    async def delete_run(self, run_id: UUID) -> None:
        """Delete a run and its events atomically."""
        await self._execute(
            lambda storage: storage.delete_run(run_id), failure=f"failed to delete run {run_id}"
        )

    async def clear(self) -> None:
        """Delete all stored events and runs atomically."""
        await self._execute(
            lambda storage: storage.clear(), failure="failed to clear stored history"
        )

    async def flush(self) -> None:
        """Wait until every operation submitted before is completed.

        A failure is raised by the operation or its future, not here.
        """
        future = self._worker.flush()
        if future is not None:
            await asyncio.wrap_future(future)

    async def close(self, timeout: float | None = None) -> None:
        """Complete the submitted operations, and close the database.

        New operations are refused from now on, even if this call is cancelled.
        After ``timeout`` seconds, waiting operations fail with
        ``StorageClosedError``. The one that is running cannot be stopped.

        Raises:
            StorageError: If writes were lost, or may have been.
        """
        if timeout is not None and not timeout >= 0:
            raise ValueError("timeout must not be negative")
        worker = self._worker
        worker.check_can_wait()
        known_loss = worker.loss
        worker.request_close()
        try:
            await asyncio.wait_for(asyncio.wrap_future(worker.finished), timeout)
        except TimeoutError:
            worker.expire()
        # The timeout of another caller also ends this call.
        if worker.loss != known_loss:
            lost, unknown = worker.loss
            raise StorageError(
                f"closing the storage timed out: {lost} writes were not stored, "
                f"and the outcome of {unknown} running writes is unknown"
            )

    def _check_can_wait(self) -> None:
        """Raise in the storage thread, where waiting for a write never ends."""
        self._worker.check_can_wait()

    async def _wait(self, job: Job) -> Any:
        return await asyncio.wrap_future(self._worker.submit(job))

    async def _execute(
        self, action: Callable[[SQLiteStorageBackend], Any], failure: str | None = None
    ) -> Any:
        return await self._wait(Job(action=action, failure=failure))


def _rows(
    message: str, convert: Callable[[Any], dict[str, Any]], records: Iterable[Any]
) -> list[dict[str, Any]]:
    """Convert records now, so that later changes of them have no effect."""
    try:
        return [convert(record) for record in records]
    except (TypeError, ValueError) as exc:
        raise StorageError(message) from exc


def _run_job(run: AgentRun) -> Job:
    message = f"failed to save run {run.id}"
    rows = _rows(message, SQLiteStorageBackend._run_values, [run])
    return Job(_Write(message, rows, ()), failure=message)


def _event_job(event: TraceEvent) -> Job:
    message = f"failed to save event {event.id}"
    rows = _rows(message, SQLiteStorageBackend._event_values, [event])
    return Job(_Write(message, (), rows), failure=message)


def _read_batch(
    storage: SQLiteStorageBackend, *, run_id: UUID, after: int, size: int
) -> list[TraceEvent]:
    events = storage.iter_events(run_id, after_sequence=after, batch_size=size)
    return list(islice(events, size))
