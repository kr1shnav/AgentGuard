"""Framework-independent storage contract for AgentGuard history."""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from uuid import UUID

from agentguard.core.models import AgentRun, Trace, TraceEvent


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
