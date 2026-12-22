from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
from uuid import uuid4

import pytest

from agentguard.core import EventType
from agentguard.core.exceptions import TraceNotFoundError
from agentguard.core.models import TraceEvent
from agentguard.tracing import TraceRecorder

UTC = timezone.utc


def make_event(run_id=None, *, sequence: int = 999, payload=None) -> TraceEvent:
    return TraceEvent(
        run_id=run_id or uuid4(),
        sequence=sequence,
        event_type=EventType.RUN_STARTED,
        timestamp=datetime.now(UTC),
        payload=payload or {"source": "test"},
    )


def test_record_single_event_assigns_sequence_one() -> None:
    recorder = TraceRecorder()
    event = make_event()

    recorded = recorder.record(event)

    assert recorded.sequence == 1
    assert recorder.get_events(event.run_id) == (recorded,)


def test_multiple_events_are_sequenced_per_run() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()

    recorded = [recorder.record(make_event(run_id)) for _ in range(3)]

    assert [event.sequence for event in recorded] == [1, 2, 3]


def test_runs_have_independent_sequences() -> None:
    recorder = TraceRecorder()
    first_run, second_run = uuid4(), uuid4()

    assert recorder.record(make_event(first_run)).sequence == 1
    assert recorder.record(make_event(second_run)).sequence == 1
    assert recorder.record(make_event(first_run)).sequence == 2


def test_record_does_not_mutate_original_and_preserves_fields() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()
    payload = {"nested": {"value": 1}}
    original = make_event(run_id, sequence=42, payload=payload)

    recorded = recorder.record(original)

    assert original.sequence == 42
    assert recorded.id == original.id
    assert recorded.run_id == original.run_id
    assert recorded.step_id == original.step_id
    assert recorded.event_type == original.event_type
    assert recorded.timestamp == original.timestamp
    assert recorded.payload == original.payload


def test_retrieval_returns_trace_with_empty_steps() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()
    recorder.record(make_event(run_id))

    trace = recorder.get_trace(run_id)

    assert trace.run_id == run_id
    assert [event.sequence for event in trace.events] == [1]
    assert trace.steps == []


def test_unknown_run_raises_trace_not_found() -> None:
    recorder = TraceRecorder()

    with pytest.raises(TraceNotFoundError):
        recorder.get_events(uuid4())
    with pytest.raises(TraceNotFoundError):
        recorder.get_trace(uuid4())


def test_run_ids_and_has_run() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()

    assert recorder.run_ids() == ()
    assert recorder.has_run(run_id) is False
    recorder.record(make_event(run_id))
    assert recorder.run_ids() == (run_id,)
    assert recorder.has_run(run_id) is True


def test_clear_run_and_clear_all() -> None:
    recorder = TraceRecorder()
    first_run, second_run = uuid4(), uuid4()
    recorder.record(make_event(first_run))
    recorder.record(make_event(second_run))

    recorder.clear_run(first_run)
    assert recorder.has_run(first_run) is False
    assert recorder.has_run(second_run) is True
    recorder.clear()
    assert recorder.run_ids() == ()


def test_snapshots_are_isolated_from_recorder_state() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()
    recorder.record(make_event(run_id))
    snapshot = recorder.get_events(run_id)
    trace = recorder.get_trace(run_id)

    recorder.record(make_event(run_id))

    assert len(snapshot) == 1
    assert len(trace.events) == 1
    assert len(recorder.get_events(run_id)) == 2


def test_concurrent_recording_has_unique_monotonic_sequences() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()
    count = 24
    barrier = Barrier(count)

    def record_event(_: int) -> TraceEvent:
        barrier.wait()
        return recorder.record(make_event(run_id))

    with ThreadPoolExecutor(max_workers=count) as executor:
        recorded = list(executor.map(record_event, range(count)))

    assert sorted(event.sequence for event in recorded) == list(range(1, count + 1))
    assert [event.sequence for event in recorder.get_events(run_id)] == list(range(1, count + 1))


def test_acceptance_order_is_recorded_deterministically() -> None:
    recorder = TraceRecorder()
    run_id = uuid4()
    first, second = make_event(run_id), make_event(run_id)

    first_recorded = recorder.record(first)
    second_recorded = recorder.record(second)

    assert recorder.get_events(run_id) == (first_recorded, second_recorded)
