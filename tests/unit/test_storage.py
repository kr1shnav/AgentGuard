from datetime import datetime, timezone
from typing import get_type_hints
from uuid import UUID

from agentguard.core import AgentRun
from agentguard.core.models import Trace, TraceEvent
from agentguard.storage import StorageBackend, StorageError, StorageNotFoundError

UTC = timezone.utc


def test_storage_backend_is_importable_and_runtime_checkable() -> None:
    assert StorageBackend.__name__ == "StorageBackend"
    assert StorageBackend.__module__ == "agentguard.storage.protocol"


def test_storage_backend_declares_expected_methods_and_contract_types() -> None:
    expected = {
        "save_run",
        "save_event",
        "get_run",
        "get_events",
        "get_trace",
        "list_run_ids",
        "delete_run",
        "clear",
    }

    assert expected.issubset(StorageBackend.__dict__)
    assert get_type_hints(StorageBackend.save_run)["run"] is AgentRun
    assert get_type_hints(StorageBackend.save_event)["event"] is TraceEvent
    assert get_type_hints(StorageBackend.get_run)["run_id"] is UUID
    assert get_type_hints(StorageBackend.get_trace)["return"] is Trace


class MinimalStorage:
    def __init__(self) -> None:
        self.runs: dict[UUID, AgentRun] = {}
        self.events: dict[UUID, list[TraceEvent]] = {}

    def save_run(self, run: AgentRun) -> None:
        self.runs[run.id] = run

    def save_event(self, event: TraceEvent) -> None:
        self.events.setdefault(event.run_id, []).append(event)

    def get_run(self, run_id: UUID) -> AgentRun:
        return self.runs[run_id]

    def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        return tuple(self.events[run_id])

    def get_trace(self, run_id: UUID) -> Trace:
        return Trace(run_id=run_id, events=list(self.events[run_id]))

    def list_run_ids(self) -> tuple[UUID, ...]:
        return tuple(self.runs)

    def delete_run(self, run_id: UUID) -> None:
        del self.runs[run_id]
        self.events.pop(run_id, None)

    def clear(self) -> None:
        self.runs.clear()
        self.events.clear()


def test_minimal_backend_is_structurally_compatible() -> None:
    backend = MinimalStorage()

    assert isinstance(backend, StorageBackend)


def test_storage_exception_hierarchy_and_exports() -> None:
    assert issubclass(StorageError, Exception)
    assert issubclass(StorageNotFoundError, StorageError)
    assert StorageNotFoundError.__module__ == "agentguard.storage.exceptions"


def test_minimal_backend_uses_actual_domain_identifiers() -> None:
    backend = MinimalStorage()
    run = AgentRun(agent_name="assistant")
    event = TraceEvent(
        run_id=run.id,
        sequence=7,
        event_type="custom",
        timestamp=datetime.now(UTC),
    )

    backend.save_run(run)
    backend.save_event(event)

    assert backend.get_run(run.id).id == run.id
    assert backend.get_events(run.id)[0].sequence == 7
    assert backend.get_trace(run.id).run_id == run.id
