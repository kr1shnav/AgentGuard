import io
import json
import tracemalloc
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability import (
    ExportError,
    ExportFormat,
    ModelPrice,
    PricingTable,
    RunTrace,
    build_trace,
    compute_metrics,
    diagnose,
    load_trace,
    read_trace,
    without_content,
    write_trace,
)
from agentguard.storage import SQLiteStorageBackend, StorageNotFoundError
from tests.unit.test_observability_trace import Recording

SECRET = "s3cret-content"
PRICING = PricingTable(
    currency="EUR",
    source="invented for tests",
    prices=(ModelPrice(model="m", input_per_million="0.1", output_per_million=1),),
)


@pytest.fixture
def storage():
    with SQLiteStorageBackend(":memory:") as backend:
        yield backend


@pytest.fixture
def run(storage) -> AgentRun:
    """Store a failed run with content in every kind of field."""
    recording = Recording(
        RunStatus.FAILED, timing={"duration_seconds": 9.5, "x": SECRET}, tags=[SECRET]
    )
    error = {"type": "TimeoutError", "message": SECRET, "category": "timeout"}
    agent, call, tool = uuid4(), uuid4(), uuid4()
    recording.add("run_started", metadata={"a": SECRET})
    recording.add("step_started", agent, name="Hélper \u2028", step_kind="agent", input=SECRET)
    recording.add("llm_started", call, parent_step_id=str(agent), input=[SECRET])
    recording.add(
        "llm_completed",
        call,
        parent_step_id=str(agent),
        model={"name": "m", "provider": "p", "settings": {"stop": SECRET}},
        usage={"input_tokens": 5, "output_tokens": 2, "note": SECRET, "d": {"x": SECRET, "n": 1}},
        cost={"amount": "0.5", "currency": "USD", "note": SECRET},
        source={"framework": "custom", "tags": [SECRET]},
        output={"text": SECRET},
        timing={"duration_seconds": 0.5, "note": SECRET},
    )
    recording.add("custom", call, data=SECRET, name={"nested": SECRET}, cached=SECRET)
    recording.add("tool_started", tool, parent_step_id=str(agent), guardrail={"info": SECRET})
    recording.add("tool_failed", tool, parent_step_id=str(agent), error=error, tags=[SECRET])
    recording.add("step_failed", agent, error=SECRET)
    recording.add("run_failed", error=error)
    storage.save_run(recording.run)
    for event in recording.events:
        storage.save_event(event)
    return recording.run


def export(storage, run_id, **options) -> str:
    output = io.StringIO()
    write_trace(storage, run_id, output, **options)
    return output.getvalue()


@pytest.mark.parametrize("format", ExportFormat)
def test_round_trip(storage, run, format) -> None:
    exported = read_trace(io.StringIO(export(storage, run.id, format=format)))
    assert exported.run == storage.get_run(run.id)
    assert exported.events == tuple(storage.get_events(run.id))
    assert exported.has_content
    assert exported.trace() == load_trace(storage, run.id)


def test_json_contains_the_derived_records(storage, run) -> None:
    text = export(storage, run.id, pricing=PRICING)
    document = json.loads(text)
    trace = load_trace(storage, run.id)
    assert list(document) == [
        "schema",
        "version",
        "includes_events",
        "includes_content",
        "run",
        "trace",
        "metrics",
        "failures",
        "issues",
        "spans",
        "events",
    ]
    assert (document["schema"], document["version"]) == ("agentguard.trace", 1)
    metrics = compute_metrics(trace, PRICING).model_dump(mode="json")
    assert document["metrics"] == metrics
    assert document["metrics"]["cost"]["estimated"]["amount"] == "0.0000025"
    assert document["failures"] == diagnose(trace).model_dump(mode="json")
    assert document["issues"] == [issue.model_dump(mode="json") for issue in trace.issues]
    assert [span["parent_id"] for span in document["spans"]] == [
        None,
        document["spans"][0]["id"],
        document["spans"][0]["id"],
    ]
    assert [event["sequence"] for event in document["events"]] == list(range(1, 10))
    assert document["trace"]["run_duration"] == {"seconds": 9.5, "source": "measured"}
    assert document["trace"]["started_at"] == document["events"][0]["timestamp"]
    assert text.isascii()


def test_lines_contain_the_same_records_as_json(storage, run) -> None:
    document = json.loads(export(storage, run.id))
    records = [json.loads(line) for line in export(storage, run.id, format="jsonl").splitlines()]
    assert records[0]["record"] == "header" and records[-1] == {"record": "end"}
    for name in ("run", "trace", "metrics", "failures"):
        assert [r["data"] for r in records if r["record"] == name] == [document[name]]
    for name in ("issue", "span", "event"):
        assert [r["data"] for r in records if r["record"] == name] == document[name + "s"]


@pytest.mark.parametrize("format", ExportFormat)
def test_content_can_be_left_out(storage, run, format) -> None:
    assert SECRET in export(storage, run.id, format=format)
    text = export(storage, run.id, format=format, include_content=False)
    assert SECRET not in text
    exported = read_trace(io.StringIO(text))
    assert not exported.has_content
    assert exported.run.metadata == {"framework": "custom", "timing": {"duration_seconds": 9.5}}

    full, reduced = load_trace(storage, run.id), exported.trace()
    dropped = {"attributes", "error"}
    for before, after in zip(full.spans, reduced.spans, strict=True):
        assert after.model_dump(exclude=dropped) == before.model_dump(exclude=dropped)
    assert compute_metrics(reduced, PRICING) == compute_metrics(full, PRICING)
    (tool, outer) = sorted(diagnose(reduced).failures, key=lambda item: item.sequence)
    assert tool.error.model_dump(exclude_none=True) == {
        "type": "TimeoutError",
        "category": "timeout",
    }


@pytest.mark.parametrize("format", ExportFormat)
def test_events_can_be_left_out(storage, run, format) -> None:
    text = export(storage, run.id, format=format, include_events=False)
    assert '"payload"' not in text and '"span' in text
    exported = read_trace(io.StringIO(text))
    assert exported.events is None and exported.run.id == run.id
    with pytest.raises(ExportError, match="no events"):
        exported.trace()


@pytest.mark.parametrize("format", ExportFormat)
@pytest.mark.parametrize("status", RunStatus)
def test_run_without_events_or_metadata(storage, format, status) -> None:
    run = AgentRun(agent_name="a", status=status)
    storage.save_run(run)
    exported = read_trace(io.StringIO(export(storage, run.id, format=format)))
    assert exported.run == run and exported.events == ()


def test_unknown_run_and_format_write_nothing(storage, run) -> None:
    output = io.StringIO()
    with pytest.raises(StorageNotFoundError):
        write_trace(storage, uuid4(), output)
    with pytest.raises(ValueError, match="xml"):
        write_trace(storage, run.id, output, format="xml")
    assert output.getvalue() == ""


def test_numbers_unknown_to_json_become_null(storage) -> None:
    recording = Recording()
    recording.add("custom", value=[float("nan"), {"x": float("inf")}, 1.5], text="\ud800")
    storage.save_run(recording.run)

    class Backend:
        get_run = staticmethod(lambda run_id: recording.run)
        get_events = staticmethod(lambda run_id: recording.events)

    text = export(Backend(), recording.run.id)
    json.loads(text, parse_constant=pytest.fail)
    (event,) = read_trace(io.StringIO(text)).events
    assert event.payload == {"value": [None, {"x": None}, 1.5], "text": "\ud800"}


def test_events_recorded_during_the_export_are_left_out(storage, run) -> None:
    class Growing(SQLiteStorageBackend):
        passes = 0

        def iter_events(self, run_id, **options):
            self.passes += 1
            if self.passes == 2:
                late = TraceEvent(
                    run_id=run_id,
                    sequence=10,
                    event_type="custom",
                    timestamp=datetime.now(timezone.utc),
                )
                self.save_event(late)
            return super().iter_events(run_id, **options)

    with Growing(":memory:") as growing:
        growing.save_run(run)
        for event in storage.get_events(run.id):
            growing.save_event(event)
        assert len(read_trace(io.StringIO(export(growing, run.id))).events) == 9
        assert len(growing.get_events(run.id)) == 10


@pytest.mark.parametrize("format", ExportFormat)
def test_truncated_exports_are_rejected(storage, run, format) -> None:
    text = export(storage, run.id, format=format)
    lines = text.splitlines(keepends=True)
    for count in range(len(lines)):
        with pytest.raises(ExportError):
            read_trace(io.StringIO("".join(lines[:count])))
    without_event = [line for line in lines if '"sequence":4,' not in line]
    assert len(without_event) == len(lines) - 1
    with pytest.raises(ExportError, match="number of events"):
        read_trace(io.StringIO("".join(without_event)))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        "5",
        "{}",
        "not json",
        '{"record": "header"}',
        '{"schema": "other"}',
        '{"schema": "agentguard.trace", "version": 2}',
        '{"schema": "agentguard.trace", "version": 1}',
        '{"schema": "agentguard.trace", "version": 1, "run": 1, "trace": 1, "includes_events": 0}',
        '{"record":"header","schema":"agentguard.trace","version":1}\n5\n',
        pytest.param("[" * 100_000, id="deeply nested"),
    ],
)
def test_other_input_is_rejected(text) -> None:
    with pytest.raises(ExportError):
        read_trace(io.StringIO(text))


def test_validation_errors_do_not_quote_content(storage, run) -> None:
    document = json.loads(export(storage, run.id))
    document["run"]["status"] = SECRET
    with pytest.raises(ExportError, match="status") as caught:
        read_trace(io.StringIO(json.dumps(document)))
    assert SECRET not in str(caught.value)


def test_large_payloads_are_not_held_in_memory(storage) -> None:
    run = AgentRun(agent_name="a", status=RunStatus.RUNNING)
    storage.save_run(run)
    now = datetime.now(timezone.utc)
    for number in range(1, 2001):
        storage.save_event(
            TraceEvent(
                run_id=run.id,
                sequence=number,
                event_type="custom",
                timestamp=now,
                payload={"data": f"{number:010}" * 2_000},
            )
        )

    class Counter:
        size = 0

        def write(self, text: str) -> None:
            self.size += len(text)

    output = Counter()
    tracemalloc.start()
    try:
        write_trace(storage, run.id, output, format="jsonl")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert output.size > 40_000_000
    assert peak < output.size / 5


def test_trace_of_a_reformatted_document_is_read(storage, run) -> None:
    text = json.dumps(json.loads(export(storage, run.id)), indent=4)
    trace = read_trace(io.StringIO(text)).trace()
    assert isinstance(trace, RunTrace) and trace == build_trace(run, storage.get_events(run.id))


def test_without_content_keeps_descriptive_fields_only(storage, run) -> None:
    public = without_content(run)
    assert public.metadata == {"framework": "custom", "timing": {"duration_seconds": 9.5}}
    assert public.agent_name == run.agent_name
    assert run.metadata["tags"] == [SECRET]
    events = [without_content(event) for event in storage.get_events(run.id)]
    assert SECRET not in "".join(event.model_dump_json() for event in events)
    assert {"name": "m", "provider": "p"} in [event.payload.get("model") for event in events]
