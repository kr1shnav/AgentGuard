"""Asynchronous counterpart of the AgentGuard storage contract."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from concurrent.futures import Future
from typing import Protocol, runtime_checkable
from uuid import UUID

from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage.query import RunPage, RunQuery


@runtime_checkable
class AsyncStorageBackend(Protocol):
    """Contract of :class:`StorageBackend` with coroutines.

    An operation that returned is complete: what it wrote is stored. If it is
    cancelled, it had its full effect or none. Operations take effect in the
    order in which they were started.

    ``isinstance`` compares the names of methods only. An asynchronous backend
    therefore also passes for a ``StorageBackend``; test for this type first.
    """

    async def save_run(self, run: AgentRun) -> None:
        """Save or update a run atomically, keyed by ``run.id``."""

    async def save_event(self, event: TraceEvent) -> None:
        """Append one event atomically without changing its sequence number."""

    async def save_events(self, events: Iterable[TraceEvent]) -> None:
        """Append events atomically: all of them, or none."""

    async def get_run(self, run_id: UUID) -> AgentRun:
        """Return an isolated run snapshot.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """

    async def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        """Return an isolated, sequence-ordered event snapshot atomically.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """

    async def get_trace(self, run_id: UUID) -> Trace:
        """Return a coherent isolated trace snapshot atomically.

        Raises:
            StorageNotFoundError: If no history for ``run_id`` is stored.
        """

    async def list_run_ids(self) -> tuple[UUID, ...]:
        """Return known run IDs as an isolated snapshot."""

    async def delete_run(self, run_id: UUID) -> None:
        """Delete a run and related history atomically.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """

    async def clear(self) -> None:
        """Atomically clear all stored history."""

    async def flush(self) -> None:
        """Wait until every operation submitted before is completed.

        Failures are reported to those who submitted the operations, not here.
        """

    async def close(self, timeout: float | None = None) -> None:
        """Refuse new operations, complete the submitted ones, and release resources.

        Closing again is allowed. Operations that are still waiting after
        ``timeout`` seconds fail.

        Raises:
            StorageError: If writes were lost because the timeout expired.
        """


@runtime_checkable
class AsyncQueryableStorage(AsyncStorageBackend, Protocol):
    """Asynchronous storage that can also search runs and read in batches.

    Implementing it is optional; check with ``isinstance`` before use.
    """

    async def query_runs(self, query: RunQuery) -> RunPage:
        """Return one page of matching runs in a deterministic order.

        The page and the total describe the same state of the storage.
        """

    def iter_events(
        self, run_id: UUID, *, after_sequence: int = -1, batch_size: int = 500
    ) -> AsyncIterator[TraceEvent]:
        """Iterate over events with a greater sequence in sequence order.

        This is not a coroutine; use it directly with ``async for``. Events
        appended during the iteration can be included.

        Raises:
            StorageNotFoundError: During iteration, at the first event if no
                run with ``run_id`` is stored, or later if it was deleted.
        """


@runtime_checkable
class WriteBehindStorage(AsyncStorageBackend, Protocol):
    """Asynchronous storage that also accepts writes without waiting for them.

    Both methods can be called from any thread, with or without an event loop.
    The result of the future tells whether the record was stored; cancelling it
    withdraws a write that has not started. Implementing it is optional.
    """

    def submit_run(self, run: AgentRun) -> Future[None]:
        """Submit a run, waiting for space if too many writes are pending."""

    def submit_event(self, event: TraceEvent) -> Future[None]:
        """Submit an event.

        Raises:
            StorageQueueFullError: If too many writes are pending and the
                storage is configured not to wait.
        """
