from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from agentguard.core import AgentRun
from agentguard.core.models import TraceEvent
from agentguard.storage import (
    SQLiteStorageBackend,
    StorageError,
    StorageNotFoundError,
)

UTC = timezone.utc


def make_event(run_id, sequence: int, *, event_id=None, step_id=None) -> TraceEvent:
    return TraceEvent(
        id=event_id or uuid4(),
        run_id=run_id,
        step_id=step_id,
        sequence=sequence,
        event_type="custom",
        timestamp=datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC),
        payload={"nested": {"value": sequence}, "items": ["ok"]},
    )


def test_save_and_retrieve_run_event_and_trace() -> None:
    backend = SQLiteStorageBackend()
    run = AgentRun(agent_name="assistant", metadata={"env": "test"})
    event = make_event(run.id, 4)
    backend.save_run(run)
    backend.save_event(event)

    retrieved_run = backend.get_run(run.id)
    retrieved_event = backend.get_events(run.id)[0]
    trace = backend.get_trace(run.id)

    assert retrieved_run.id == run.id
    assert retrieved_run.metadata == run.metadata
    assert retrieved_event.id == event.id
    assert retrieved_event.timestamp == event.timestamp
    assert retrieved_event.payload == event.payload
    assert trace.run_id == run.id
    assert trace.steps == []
    assert trace.events == [retrieved_event]
    backend.close()


def test_list_delete_and_clear() -> None:
    backend = SQLiteStorageBackend()
    first, second = AgentRun(agent_name="first"), AgentRun(agent_name="second")
    backend.save_run(first)
    backend.save_run(second)
    backend.save_event(make_event(first.id, 1))

    assert backend.list_run_ids() == tuple(sorted((first.id, second.id), key=str))
    backend.delete_run(first.id)
    assert backend.list_run_ids() == (second.id,)
    with pytest.raises(StorageNotFoundError):
        backend.get_events(first.id)
    backend.clear()
    assert backend.list_run_ids() == ()
    backend.close()


def test_event_ordering_and_independent_runs() -> None:
    backend = SQLiteStorageBackend()
    first, second = AgentRun(agent_name="first"), AgentRun(agent_name="second")
    backend.save_run(first)
    backend.save_run(second)
    backend.save_event(make_event(first.id, 2))
    backend.save_event(make_event(first.id, 1))
    backend.save_event(make_event(second.id, 1))

    assert [event.sequence for event in backend.get_events(first.id)] == [1, 2]
    assert [event.sequence for event in backend.get_events(second.id)] == [1]
    backend.close()


def test_duplicate_event_id_and_sequence_conflicts_are_rejected() -> None:
    backend = SQLiteStorageBackend()
    run = AgentRun(agent_name="assistant")
    event_id = uuid4()
    backend.save_run(run)
    backend.save_event(make_event(run.id, 1, event_id=event_id))

    with pytest.raises(StorageError):
        backend.save_event(make_event(run.id, 2, event_id=event_id))
    with pytest.raises(StorageError):
        backend.save_event(make_event(run.id, 1))
    backend.close()


def test_missing_run_and_event_relationship_are_rejected() -> None:
    backend = SQLiteStorageBackend()
    run_id = uuid4()

    with pytest.raises(StorageNotFoundError):
        backend.get_run(run_id)
    with pytest.raises(StorageNotFoundError):
        backend.get_events(run_id)
    with pytest.raises(StorageNotFoundError):
        backend.get_trace(run_id)
    with pytest.raises(StorageNotFoundError):
        backend.save_event(make_event(run_id, 1))
    with pytest.raises(StorageNotFoundError):
        backend.delete_run(run_id)
    backend.close()


def test_returned_objects_are_isolated() -> None:
    backend = SQLiteStorageBackend()
    run = AgentRun(agent_name="assistant", metadata={"nested": {"value": 1}})
    backend.save_run(run)
    backend.save_event(make_event(run.id, 1))

    retrieved_run = backend.get_run(run.id)
    retrieved_run.metadata["nested"]["value"] = 99
    retrieved_event = backend.get_events(run.id)[0]
    retrieved_event.payload["nested"]["value"] = 99

    assert backend.get_run(run.id).metadata["nested"]["value"] == 1
    assert backend.get_events(run.id)[0].payload["nested"]["value"] == 1
    backend.close()


def test_file_database_survives_close_and_reopen(tmp_path: Path) -> None:
    database = tmp_path / "agentguard.sqlite"
    run = AgentRun(agent_name="persistent")
    first = SQLiteStorageBackend(database)
    first.save_run(run)
    first.save_event(make_event(run.id, 1))
    first.close()

    second = SQLiteStorageBackend(database)
    assert second.get_run(run.id).id == run.id
    assert second.get_events(run.id)[0].sequence == 1
    second.close()


def test_context_manager_closes_backend(tmp_path: Path) -> None:
    database = tmp_path / "context.sqlite"
    with SQLiteStorageBackend(database) as backend:
        backend.save_run(AgentRun(agent_name="context"))
