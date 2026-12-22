from datetime import datetime, timezone
from uuid import UUID

import pytest

from agentguard.core import AgentRun, EventType
from agentguard.core.exceptions import InvalidStateTransitionError
from agentguard.core.lifecycle import start_run
from agentguard.core.models import Trace, TraceEvent
from agentguard.storage import StorageError
from agentguard.tracing import EventDispatcher, TraceRecorder, TracingService

UTC = timezone.utc


class FakeStorage:
    def __init__(self) -> None:
        self.runs: dict[UUID, AgentRun] = {}
        self.events: dict[UUID, list[TraceEvent]] = {}
        self.saved_events: list[TraceEvent] = []
        self.fail_run_writes = False
        self.fail_event_writes = False

    def save_run(self, run: AgentRun) -> None:
        if self.fail_run_writes:
            raise StorageError("run write failed")
        self.runs[run.id] = run

    def save_event(self, event: TraceEvent) -> None:
        if self.fail_event_writes:
            raise StorageError("event write failed")
        self.saved_events.append(event)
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


def make_event(run_id: UUID) -> TraceEvent:
    return TraceEvent(
        run_id=run_id,
        sequence=999,
        event_type=EventType.CUSTOM,
        timestamp=datetime.now(UTC),
    )


def make_service() -> tuple[TracingService, FakeStorage, TraceRecorder]:
    storage = FakeStorage()
    recorder = TraceRecorder()
    return TracingService(storage, recorder), storage, recorder


def test_run_creation_persists_before_events() -> None:
    service, storage, _ = make_service()
    run = AgentRun(agent_name="assistant")

    service.start_run(run)
    recorded = service.record_event(make_event(run.id))

    assert storage.runs[run.id] == run
    assert storage.saved_events == [recorded]


def test_event_recording_persists_exact_sequenced_event() -> None:
    service, storage, recorder = make_service()
    run = AgentRun(agent_name="assistant")
    service.start_run(run)

    first = service.record_event(make_event(run.id))
    second = service.record_event(make_event(run.id))

    assert [first.sequence, second.sequence] == [1, 2]
    assert storage.saved_events == list(recorder.get_events(run.id))


def test_independent_runs_have_independent_sequences() -> None:
    service, _, _ = make_service()
    first, second = AgentRun(agent_name="first"), AgentRun(agent_name="second")
    service.start_run(first)
    service.start_run(second)

    assert service.record_event(make_event(first.id)).sequence == 1
    assert service.record_event(make_event(second.id)).sequence == 1


def test_completion_and_failure_use_core_lifecycle_validation() -> None:
    service, storage, _ = make_service()
    run = AgentRun(agent_name="assistant")
    service.start_run(run)

    with pytest.raises(InvalidStateTransitionError):
        service.complete_run(run)

    running = start_run(run, timestamp=datetime.now(UTC))
    completed = service.complete_run(running, timestamp=datetime.now(UTC))
    assert completed.status == "completed"
    assert storage.runs[run.id].status == "completed"


def test_failure_lifecycle_is_persisted() -> None:
    service, storage, _ = make_service()
    run = AgentRun(agent_name="assistant", status="running")
    service.start_run(run)

    failed = service.fail_run(run, timestamp=datetime.now(UTC))

    assert failed.status == "failed"
    assert storage.runs[run.id].status == "failed"


def test_retrieval_exposes_persisted_and_live_traces() -> None:
    service, _, _ = make_service()
    run = AgentRun(agent_name="assistant")
    service.start_run(run)
    service.record_event(make_event(run.id))

    assert service.get_run(run.id).id == run.id
    assert len(service.get_events(run.id)) == 1
    assert service.get_trace(run.id).run_id == run.id
    assert tuple(service.get_live_trace(run.id).events) == service.get_events(run.id)


def test_storage_failure_on_run_creation_is_propagated() -> None:
    service, storage, recorder = make_service()
    storage.fail_run_writes = True

    with pytest.raises(StorageError, match="run write failed"):
        service.start_run(AgentRun(agent_name="assistant"))

    assert recorder.run_ids() == ()


def test_storage_failure_after_recording_preserves_recorder_event() -> None:
    service, storage, recorder = make_service()
    run = AgentRun(agent_name="assistant")
    service.start_run(run)
    storage.fail_event_writes = True
    event = make_event(run.id)

    with pytest.raises(StorageError, match="event write failed"):
        service.record_event(event)

    recorded = recorder.get_events(run.id)
    assert len(recorded) == 1
    assert recorded[0].sequence == 1
    assert storage.saved_events == []


def test_dispatcher_registration_is_explicit_and_optional() -> None:
    service, storage, _ = make_service()
    run = AgentRun(agent_name="assistant")
    service.start_run(run)
    dispatcher = EventDispatcher()
    service.register_event_handler(dispatcher, EventType.CUSTOM)

    event = make_event(run.id)
    dispatcher.dispatch(event)

    assert storage.saved_events[0].sequence == 1


def test_service_instances_have_isolated_dependencies() -> None:
    first, first_storage, _ = make_service()
    second, second_storage, _ = make_service()
    first_run = AgentRun(agent_name="first")
    second_run = AgentRun(agent_name="second")
    first.start_run(first_run)
    second.start_run(second_run)

    first.record_event(make_event(first_run.id))

    assert first_storage.list_run_ids() == (first_run.id,)
    assert second_storage.list_run_ids() == (second_run.id,)
    with pytest.raises(KeyError):
        second_storage.get_events(first_run.id)
