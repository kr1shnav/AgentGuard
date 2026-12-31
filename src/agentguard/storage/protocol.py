"""Framework-independent storage contract for AgentGuard history."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable
from uuid import UUID

from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage.query import EventPosition, RunPage, RunQuery, RunStatistics


@runtime_checkable
class StorageBackend(Protocol):
    """Synchronous contract implemented by persistent AgentGuard backends.

    Implementations must validate inputs before writing, preserve recorder-
    assigned event sequences, and return isolated snapshots from read methods.
    Methods do not accept framework-specific objects or assign event ordering.
    """

    def save_run(self, run: AgentRun) -> None:
        """Save or update a run atomically, keyed by ``run.id``."""

    def save_event(self, event: TraceEvent) -> None:
        """Append one event atomically without changing its sequence number."""

    def get_run(self, run_id: UUID) -> AgentRun:
        """Return an isolated run snapshot.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """

    def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        """Return an isolated, sequence-ordered event snapshot atomically.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """

    def get_trace(self, run_id: UUID) -> Trace:
        """Return a coherent isolated trace snapshot atomically.

        Raises:
            StorageNotFoundError: If no history for ``run_id`` is stored.
        """

    def list_run_ids(self) -> tuple[UUID, ...]:
        """Return known run IDs as an isolated snapshot."""

    def delete_run(self, run_id: UUID) -> None:
        """Delete a run and related history atomically.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """

    def clear(self) -> None:
        """Atomically clear all stored history."""


@runtime_checkable
class QueryableStorage(StorageBackend, Protocol):
    """Storage that can also search runs and read long histories in batches.

    Implementing it is optional; check with ``isinstance`` before use.
    """

    def query_runs(self, query: RunQuery) -> RunPage:
        """Return one page of matching runs in a deterministic order.

        The page and the total describe the same state of the storage.
        """

    def iter_events(
        self, run_id: UUID, *, after_sequence: int = -1, batch_size: int = 500
    ) -> Iterator[TraceEvent]:
        """Iterate over events with a greater sequence in sequence order.

        Events are read in batches, and the storage is not locked in between.
        Events appended meanwhile can therefore be included.

        Raises:
            StorageNotFoundError: On the call if no run with ``run_id`` is
                stored, or during iteration if the run was deleted meanwhile.
        """


@runtime_checkable
class StatisticsStorage(QueryableStorage, Protocol):
    """Storage that can also count runs and events without returning them.

    Implementing it is optional; check with ``isinstance`` before use.
    """

    def run_statistics(self, query: RunQuery) -> RunStatistics:
        """Return figures of all matching runs. Order and page of the query are ignored."""

    def event_position(self, run_id: UUID) -> EventPosition:
        """Return the number and the last sequence of the stored events of a run.

        Raises:
            StorageNotFoundError: If no run with ``run_id`` is stored.
        """
