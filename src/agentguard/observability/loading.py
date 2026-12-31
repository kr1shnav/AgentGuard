"""Reading traces of stored runs."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import UUID

from agentguard.core.models import TraceEvent
from agentguard.observability.trace import RunTrace, TraceBuilder
from agentguard.storage.protocol import QueryableStorage, StorageBackend

# Payloads can be large, and up to two batches are in memory at a time.
_BATCH_SIZE = 100


def iter_run_events(
    storage: StorageBackend, run_id: UUID, *, after_sequence: int = -1
) -> Iterator[TraceEvent]:
    """Iterate over the events of a run, in batches if the storage supports it."""
    if isinstance(storage, QueryableStorage):
        return storage.iter_events(run_id, after_sequence=after_sequence, batch_size=_BATCH_SIZE)
    return (event for event in storage.get_events(run_id) if event.sequence > after_sequence)


def load_trace(storage: StorageBackend, run_id: UUID) -> RunTrace:
    """Derive the trace of a stored run.

    Raises:
        StorageNotFoundError: If the run is not stored.
    """
    # The run is read first: if it ends meanwhile, its status is outdated, but
    # its last events are not reported as missing.
    builder = TraceBuilder(storage.get_run(run_id))
    for event in iter_run_events(storage, run_id):
        builder.add(event)
    return builder.build()


__all__ = ["iter_run_events", "load_trace"]
