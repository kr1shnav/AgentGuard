from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from agentguard.core import AgentRun, EventType, RunStatus
from agentguard.core.exceptions import InvalidStateTransitionError, TraceNotFoundError
from agentguard.core.lifecycle import start_run
from agentguard.core.models import TraceEvent
from agentguard.storage import (
    SQLiteStorageBackend,
    StorageError,
    StorageNotFoundError,
)
from agentguard.tracing import EventDispatcher, TraceRecorder, TracingService

UTC = timezone.utc


def make_event(run_id: UUID, *, step_id: UUID | None = None) -> TraceEvent:
    return TraceEvent(
        id=uuid4(),
        run_id=run_id,
        step_id=step_id,
        sequence=999,
        event_type=EventType.CUSTOM,
        timestamp=datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC),
        payload={"source": "integration", "nested": {"enabled": True}},
    )


def make_service(database: Path) -> tuple[TracingService, SQLiteStorageBackend, TraceRecorder]:
    storage = SQLiteStorageBackend(database)
    recorder = TraceRecorder()
    return TracingService(storage, recorder), storage, recorder


def start_persisted_run(service: TracingService, *, name: str = "assistant") -> AgentRun:
    pending = AgentRun(agent_name=name)
    running = start_run(pending, timestamp=datetime(2026, 1, 2, tzinfo=UTC))
    service.start_run(running)
    return running


def test_run_lifecycle_states_are_persisted(tmp_path: Path) -> None:
    database = tmp_path / "lifecycle.sqlite"

    completed_service, completed_storage, _ = make_service(database)
    completed_run = start_persisted_run(completed_service, name="completed")
    completed = completed_service.complete_run(
        completed_run, timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC)
    )
    assert completed_service.get_run(completed.id).status is RunStatus.COMPLETED
    completed_storage.close()

    failed_service, failed_storage, _ = make_service(tmp_path / "failed.sqlite")
    failed_run = start_persisted_run(failed_service, name="failed")
    failed = failed_service.fail_run(failed_run, timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC))
    assert failed_service.get_run(failed.id).status is RunStatus.FAILED
    failed_storage.close()

    cancelled_service, cancelled_storage, _ = make_service(tmp_path / "cancelled.sqlite")
    cancelled_run = start_persisted_run(cancelled_service, name="cancelled")
    cancelled = cancelled_service.cancel_run(
        cancelled_run, timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC)
    )
    assert cancelled_service.get_run(cancelled.id).status is RunStatus.CANCELLED
    cancelled_storage.close()

    timeout_service, timeout_storage, _ = make_service(tmp_path / "timeout.sqlite")
    timeout_run = start_persisted_run(timeout_service, name="timeout")
    timed_out = timeout_service.timeout_run(
        timeout_run, timestamp=datetime(2026, 1, 2, 1, tzinfo=UTC)
    )
    assert timeout_service.get_run(timed_out.id).status is RunStatus.TIMED_OUT
    timeout_storage.close()


def test_invalid_lifecycle_transition_and_unknown_history_are_handled(tmp_path: Path) -> None:
    service, storage, _ = make_service(tmp_path / "unknown.sqlite")
    pending = AgentRun(agent_name="pending")
    service.start_run(pending)

    with pytest.raises(InvalidStateTransitionError):
        service.complete_run(pending)

    unknown_id = uuid4()
    with pytest.raises(StorageNotFoundError):
        service.get_run(unknown_id)
    with pytest.raises(StorageNotFoundError):
        service.get_events(unknown_id)
    with pytest.raises(StorageNotFoundError):
        service.get_trace(unknown_id)
    with pytest.raises(TraceNotFoundError):
        service.get_live_trace(unknown_id)
    storage.close()


def test_multiple_events_preserve_sequences_fields_and_relationships(tmp_path: Path) -> None:
    service, storage, recorder = make_service(tmp_path / "events.sqlite")
    run = start_persisted_run(service)
    step_id = uuid4()
    original_events = [make_event(run.id), make_event(run.id, step_id=step_id)]

    recorded_events = [service.record_event(event) for event in original_events]
    persisted_events = service.get_events(run.id)

    assert [event.sequence for event in recorded_events] == [1, 2]
    assert persisted_events == tuple(recorded_events)
    assert tuple(recorder.get_trace(run.id).events) == persisted_events
    assert persisted_events[0].id == original_events[0].id
    assert persisted_events[1].step_id == step_id
    assert persisted_events[1].timestamp == original_events[1].timestamp
    assert persisted_events[1].payload == original_events[1].payload
    storage.close()


def test_independent_runs_have_independent_event_sequences(tmp_path: Path) -> None:
    service, storage, _ = make_service(tmp_path / "independent.sqlite")
    first = start_persisted_run(service, name="first")
    second = start_persisted_run(service, name="second")

    first_events = [service.record_event(make_event(first.id)) for _ in range(2)]
    second_events = [service.record_event(make_event(second.id)) for _ in range(2)]

    assert [event.sequence for event in first_events] == [1, 2]
    assert [event.sequence for event in second_events] == [1, 2]
    storage.close()


def test_retrieval_and_empty_history_are_deterministic(tmp_path: Path) -> None:
    service, storage, _ = make_service(tmp_path / "retrieval.sqlite")
    empty_run = start_persisted_run(service, name="empty")
    populated_run = start_persisted_run(service, name="populated")
    recorded = service.record_event(make_event(populated_run.id))

    assert service.get_events(empty_run.id) == ()
    assert service.get_trace(empty_run.id).events == []
    assert service.get_trace(populated_run.id).events == [recorded]
    storage.close()


def test_history_survives_backend_and_service_recreation(tmp_path: Path) -> None:
    database = tmp_path / "persistent.sqlite"
    first_service, first_storage, _ = make_service(database)
    run = start_persisted_run(first_service)
    recorded = first_service.record_event(make_event(run.id))
    first_storage.close()

    second_service, second_storage, second_recorder = make_service(database)
    assert second_service.get_run(run.id).id == run.id
    assert second_service.get_events(run.id) == (recorded,)
    assert second_service.get_trace(run.id).events == [recorded]
    with pytest.raises(TraceNotFoundError):
        second_service.get_live_trace(run.id)
    assert second_recorder.run_ids() == ()
    second_storage.close()


class FailingEventSQLiteStorage(SQLiteStorageBackend):
    def save_event(self, event: TraceEvent) -> None:
        raise StorageError(f"simulated failure for {event.id}")


def test_storage_failure_after_recording_exposes_divergence_without_retry(
    tmp_path: Path,
) -> None:
    database = tmp_path / "failure.sqlite"
    storage = FailingEventSQLiteStorage(database)
    recorder = TraceRecorder()
    service = TracingService(storage, recorder)
    run = start_persisted_run(service)
    event = make_event(run.id)

    with pytest.raises(StorageError, match="simulated failure"):
        service.record_event(event)

    live_events = recorder.get_events(run.id)
    assert len(live_events) == 1
    assert live_events[0].sequence == 1
    try:
        assert storage.get_events(run.id) == ()
        assert len(recorder.get_events(run.id)) == 1
    finally:
        storage.close()


def test_dispatcher_registration_integrates_without_changing_direct_recording(
    tmp_path: Path,
) -> None:
    service, storage, _ = make_service(tmp_path / "dispatcher.sqlite")
    run = start_persisted_run(service)
    dispatcher = EventDispatcher()
    service.register_event_handler(dispatcher, EventType.CUSTOM)

    dispatched = make_event(run.id)
    dispatcher.dispatch(dispatched)
    direct = service.record_event(make_event(run.id))

    persisted = service.get_events(run.id)
    assert persisted == (persisted[0], direct)
    assert persisted[0].id == dispatched.id
    assert [event.sequence for event in persisted] == [1, 2]
    storage.close()


@pytest.mark.parametrize("event_type", [EventType.LLM_FAILED, EventType.STEP_FAILED])
def test_failure_event_types_round_trip_through_storage(
    tmp_path: Path, event_type: EventType
) -> None:
    run = start_run(AgentRun(agent_name="failing-agent"))
    with SQLiteStorageBackend(tmp_path / "failures.sqlite") as storage:
        service = TracingService(storage, TraceRecorder())
        service.start_run(run)
        service.record_event(
            TraceEvent(
                run_id=run.id,
                sequence=0,
                event_type=event_type,
                timestamp=run.started_at,
                payload={"error": {"type": "RuntimeError"}},
            )
        )
        (stored,) = service.get_events(run.id)

    assert stored.event_type == event_type
    assert stored.sequence == 1
