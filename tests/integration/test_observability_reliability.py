"""Traces under concurrency, locks, crashes, damage, and size."""

from __future__ import annotations

import io
import json
import os
import random
import sqlite3
import subprocess
import sys
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
from uuid import UUID, uuid4

import pytest

import agentguard
from agentguard.core import lifecycle
from agentguard.core.enums import EventType, RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.observability import (
    DurationSource,
    ExportFormat,
    IssueCode,
    SpanStatus,
    build_trace,
    compute_metrics,
    diagnose,
    iter_run_events,
    load_trace,
    read_trace,
    write_trace,
)
from agentguard.storage import RunQuery, SQLiteStorageBackend, StorageError
from agentguard.tracing import TraceRecorder, TracingService

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def new_event(run_id, event_type, step_id=None, at=0.0, sequence=0, **payload) -> TraceEvent:
    return TraceEvent(
        run_id=run_id,
        step_id=step_id,
        sequence=sequence,
        event_type=event_type,
        timestamp=T0 + timedelta(seconds=at),
        payload=payload,
    )


def record_run(storage, *, agent_name="agent", tool_fails=False) -> UUID:
    """Record a run with one model call and one tool call."""
    service = TracingService(storage, TraceRecorder())
    run = lifecycle.start_run(AgentRun(agent_name=agent_name), timestamp=T0)
    service.start_run(run)
    clock = count()

    def record(event_type, step_id=None, **payload):
        service.record_event(new_event(run.id, event_type, step_id, next(clock), **payload))

    llm, tool = uuid4(), uuid4()
    record("run_started")
    record("llm_started", llm, input="x" * 200)
    record("llm_completed", llm, usage={"input_tokens": 2, "output_tokens": 1})
    record("tool_started", tool, name="search")
    record("tool_failed" if tool_fails else "tool_completed", tool, name="search")
    service.complete_run(run, timestamp=T0 + timedelta(seconds=9))
    record("run_completed")
    return run.id


def export(storage, run_id, format=ExportFormat.JSON) -> str:
    output = io.StringIO()
    write_trace(storage, run_id, output, format=format)
    return output.getvalue()


def codes(trace) -> list[IssueCode]:
    return [issue.code for issue in trace.issues]


def patient(path: Path, seconds: float = 60) -> str:
    """Return a URL with a lock timeout suited to the test."""
    return f"sqlite:///{path}?timeout={seconds}"


@pytest.fixture
def path(tmp_path) -> Path:
    return tmp_path / "traces.sqlite"


def start_process(code: str, *arguments: str) -> subprocess.Popen:
    """Run Python code which can import this module."""
    paths = [str(Path(agentguard.__file__).parents[1]), str(Path(__file__).parents[2])]
    return subprocess.Popen(
        [sys.executable, "-c", code, *arguments],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


# Concurrency

WRITER = """
import sys
from agentguard.storage import SQLiteStorageBackend
from tests.integration.test_observability_reliability import record_run

with SQLiteStorageBackend(sys.argv[1]) as storage:
    for number in range(10):
        record_run(storage, agent_name="process", tool_fails=number % 2 == 0)
"""


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_reading_while_threads_and_a_process_write(path, journal) -> None:
    url = patient(path)
    with SQLiteStorageBackend(url), closing(sqlite3.connect(path)) as connection:
        assert connection.execute(f"PRAGMA journal_mode={journal}").fetchone() == (journal,)
    process = start_process(WRITER, url)
    writing = threading.Event()
    writing.set()

    def write(shared):
        return [record_run(shared, tool_fails=number % 2 == 0) for number in range(5)]

    def read():
        """Check that what is visible at any moment is a consistent prefix of a run."""
        choice = random.Random(1)
        with SQLiteStorageBackend(url) as storage:
            while writing.is_set():
                page = storage.query_runs(RunQuery(limit=1000))
                assert len(page.runs) == page.total
                for run in choice.sample(page.runs, min(3, len(page.runs))):
                    trace = load_trace(storage, run.id)
                    # The terminal event is written after the status of the run.
                    assert set(codes(trace)) <= {IssueCode.MISSING_RUN_END}
                    compute_metrics(trace)
                    diagnose(trace)
                    exported = read_trace(io.StringIO(export(storage, run.id)))
                    events = storage.get_events(run.id)
                    assert exported.events == events[: len(exported.events)]

    with SQLiteStorageBackend(url) as shared, ThreadPoolExecutor(6) as pool:
        readers = [pool.submit(read) for _ in range(2)]
        try:
            writers = [pool.submit(write, shared) for _ in range(4)]
            written = [run_id for writer in writers for run_id in writer.result(120)]
            assert process.wait(120) == 0
        finally:
            writing.clear()
            process.kill()
            process.communicate()
        for reader in readers:
            reader.result(120)

        page = shared.query_runs(RunQuery(limit=1000))
        assert page.total == len(written) + 10 == 30
        assert {run.id for run in page.runs} >= set(written)
        assert shared.query_runs(RunQuery(has_failures=True)).total == 4 * 3 + 5
        assert all(load_trace(shared, run.id).issues == () for run in page.runs)


# Locks


def test_locked_database_fails_cleanly_and_recovers(path) -> None:
    with SQLiteStorageBackend(patient(path, 0.05)) as storage:
        service = TracingService(storage, TraceRecorder())
        run = lifecycle.start_run(AgentRun(agent_name="a"))
        service.start_run(run)
        service.record_event(new_event(run.id, "run_started"))
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")  # Another writer; reading is possible.
            with pytest.raises(StorageError):
                service.record_event(new_event(run.id, "custom"))
            with pytest.raises(StorageError):
                service.complete_run(run)
            assert codes(load_trace(storage, run.id)) == []
            other.execute("ROLLBACK")

            events = storage.iter_events(run.id, batch_size=1)
            assert next(events).event_type == EventType.RUN_STARTED
            output = io.StringIO()
            other.execute("BEGIN EXCLUSIVE")
            for read in (
                lambda: next(events),
                lambda: load_trace(storage, run.id),
                lambda: storage.query_runs(RunQuery()),
                lambda: write_trace(storage, run.id, output),
            ):
                with pytest.raises(StorageError):
                    read()
            assert output.getvalue() == ""
            other.execute("ROLLBACK")

        assert storage.get_run(run.id) == run
        service.complete_run(run)
        service.record_event(new_event(run.id, "run_completed"))
        trace = load_trace(storage, run.id)
        # The event lost during the lock is visible as such.
        assert codes(trace) == [IssueCode.SEQUENCE_GAP]
        assert trace.event_count == 2
        assert storage.query_runs(RunQuery(statuses=["completed"])).total == 1


def test_opening_a_locked_database_is_a_storage_error(path) -> None:
    SQLiteStorageBackend(path).close()
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(StorageError):
            SQLiteStorageBackend(patient(path, 0.05))
        other.execute("ROLLBACK")
    with SQLiteStorageBackend(path) as storage:
        assert storage.query_runs(RunQuery()).total == 0


# Crashes

CRASH = """
import sqlite3, sys
from agentguard.core.lifecycle import start_run
from agentguard.core.models import AgentRun
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService
from tests.integration.test_observability_reliability import new_event, uuid4

path = sys.argv[1]
service = TracingService(SQLiteStorageBackend(path), TraceRecorder())
run = start_run(AgentRun(agent_name="crashed"))
service.start_run(run)
agent, tool = uuid4(), uuid4()
service.record_event(new_event(run.id, "run_started"))
service.record_event(new_event(run.id, "step_started", agent, name="Agent", step_kind="agent"))
service.record_event(
    new_event(run.id, "tool_started", tool, name="search", parent_step_id=str(agent))
)
# Leave a transaction which is partly written to the file.
connection = sqlite3.connect(path)
connection.execute("PRAGMA cache_size = 1")
connection.execute("UPDATE runs SET agent_name = 'half-written'")
connection.executemany(
    "INSERT INTO runs VALUES (?, 'half-written', 'running', NULL, NULL, '{}')",
    [(str(uuid4()),) for _ in range(2000)],
)
print(run.id, flush=True)
sys.stdin.read()
"""


def test_run_of_a_killed_process(path) -> None:
    process = start_process(CRASH, str(path))
    try:
        run_id = UUID(process.stdout.readline().strip())
    finally:
        process.kill()
        process.communicate()

    with SQLiteStorageBackend(patient(path)) as storage:
        trace = load_trace(storage, run_id)
        assert trace.run.agent_name == "crashed"
        assert trace.run.status is RunStatus.RUNNING
        assert trace.issues == ()
        assert [(depth, span.name, span.status) for depth, span in trace.walk()] == [
            (0, "Agent", SpanStatus.INCOMPLETE),
            (1, "search", SpanStatus.INCOMPLETE),
        ]
        assert trace.run_duration is None
        assert diagnose(trace).failures == ()
        assert compute_metrics(trace).tools[0].incomplete == 1
        assert read_trace(io.StringIO(export(storage, run_id))).trace() == trace

        other = record_run(storage, tool_fails=True)
        assert storage.query_runs(RunQuery()).total == 2
        for filters, expected in (
            ({"statuses": ["running"]}, run_id),
            ({"has_failures": False, "tool_name": "search"}, run_id),
            ({"has_failures": True}, other),
        ):
            (run,) = storage.query_runs(RunQuery(**filters)).runs
            assert run.id == expected


# Damaged histories


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("DELETE FROM events WHERE sequence = 1", ["sequence_gap", "missing_run_start"]),
        ("DELETE FROM events WHERE sequence = 2", ["sequence_gap", "missing_start"]),
        ("DELETE FROM events WHERE sequence = 5", ["sequence_gap", "missing_end"]),
        ("DELETE FROM events WHERE sequence = 6", ["missing_run_end"]),
        ("DELETE FROM events", ["missing_run_start", "missing_run_end"]),
        (
            "UPDATE events SET sequence = 7 WHERE sequence = 1",
            ["sequence_gap", "event_after_run_end"],
        ),
        (
            "UPDATE events SET event_type = 'llm_completed' WHERE sequence = 2",
            ["duplicate_end", "missing_start"],
        ),
        (
            "UPDATE events SET event_type = 'llm_started' WHERE sequence = 3",
            ["duplicate_start", "missing_end"],
        ),
    ],
)
def test_lost_and_repeated_events_are_reported(path, change, expected) -> None:
    with SQLiteStorageBackend(path) as storage:
        run_id = record_run(storage)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(change)

        trace = load_trace(storage, run_id)
        assert codes(trace) == expected
        assert compute_metrics(trace).tokens.calls <= 1
        assert diagnose(trace).failures == ()
        assert read_trace(io.StringIO(export(storage, run_id))).trace() == trace


def test_an_event_cannot_be_stored_twice(path) -> None:
    with SQLiteStorageBackend(path) as storage:
        run_id = record_run(storage)
        events = storage.get_events(run_id)
        for repeated in (events[1], events[1].model_copy(update={"id": uuid4()})):
            with pytest.raises(StorageError):
                storage.save_event(repeated)
        assert storage.get_events(run_id) == events


def test_duration_is_known_if_the_end_was_recorded_before_the_start() -> None:
    run = AgentRun(agent_name="a")
    step = uuid4()
    events = [
        new_event(run.id, "run_started", sequence=1),
        new_event(run.id, "tool_completed", step, at=3, sequence=2),
        new_event(run.id, "tool_started", step, at=1, sequence=3),
    ]
    trace = build_trace(run, events)
    (span,) = trace.spans
    assert trace.issues == ()
    assert (span.started_at, span.ended_at) == (events[2].timestamp, events[1].timestamp)
    assert span.duration.seconds == 2


def test_numbers_beyond_the_range_of_floats_are_unknown() -> None:
    timing = {"duration_seconds": 10**400, "time_to_first_token_seconds": 10**400}
    run = AgentRun(agent_name="a", metadata={"timing": timing})
    trace = build_trace(run, [new_event(run.id, "llm_completed", uuid4(), timing=timing)])
    assert trace.run_duration is None
    assert trace.spans[0].duration is None
    assert trace.spans[0].time_to_first_token_seconds is None


@pytest.mark.parametrize("format", ExportFormat)
def test_deeply_nested_content_can_be_exported(format) -> None:
    class Graph:
        def stream(self, value, **_):
            yield {"node": value}

    nested: dict = {}
    for _ in range(150):
        nested = {"n": nested}
    run_id = uuid4()
    with SQLiteStorageBackend() as storage:
        service = TracingService(storage, TraceRecorder())
        LangGraphAdapter(service).observe(Graph(), run_id=run_id).consume(nested)
        exported = read_trace(io.StringIO(export(storage, run_id, format)))
        assert exported.events == storage.get_events(run_id)


# Runs which start or end badly


def test_run_whose_start_was_not_recorded_has_no_invented_duration() -> None:
    class Failing(TracingService):
        def record_event(self, event):
            if event.event_type == EventType.RUN_STARTED:
                raise StorageError("locked")
            return super().record_event(event)

    run_id = uuid4()
    with SQLiteStorageBackend() as storage:
        adapter = LangGraphAdapter(Failing(storage, TraceRecorder()))
        before = time.perf_counter()
        with pytest.raises(StorageError):
            adapter.observe(object(), run_id=run_id).consume({})
        elapsed = time.perf_counter() - before
        trace = load_trace(storage, run_id)
        assert trace.run.status is RunStatus.FAILED
        assert trace.run_duration.seconds <= elapsed


@pytest.mark.parametrize("framework", ["langgraph", "langchain"])
def test_run_ends_although_the_clock_was_set_back(monkeypatch, framework) -> None:
    hours = count()
    monkeypatch.setattr(lifecycle, "_utc_now", lambda: T0 - timedelta(hours=next(hours)))
    run_id = uuid4()
    with SQLiteStorageBackend() as storage:
        service = TracingService(storage, TraceRecorder())
        if framework == "langgraph":

            class Graph:
                def stream(self, value, **_):
                    yield {"node": value}

            LangGraphAdapter(service).observe(Graph(), run_id=run_id).consume({})
        else:
            runnables = pytest.importorskip("langchain_core.runnables")
            from agentguard.integrations.langchain import LangChainAdapter

            work = runnables.RunnableLambda(lambda value: value)
            LangChainAdapter(service).observe(work, run_id=run_id).invoke(1)
        trace = load_trace(storage, run_id)
        assert trace.run.status is RunStatus.COMPLETED
        assert trace.run_duration.source is DurationSource.MEASURED
        assert trace.issues == ()


# Size


def test_large_trace(path) -> None:
    spans, content = 10_000, 4_000
    with SQLiteStorageBackend(path) as storage:
        run = AgentRun(agent_name="a", status="completed", started_at=T0, finished_at=T0)
        storage.save_run(run)
        steps = [str(uuid4()) for _ in range(spans)]

        def rows():
            sequence = count(1)

            def row(event_type, step_id=None, **payload):
                number = next(sequence)
                at = (T0 + timedelta(seconds=number)).isoformat()
                text = json.dumps(payload)
                return str(uuid4()), str(run.id), step_id, number, event_type, at, text

            yield row("run_started")
            for number, step in enumerate(steps):
                kind = ("llm", "tool", "step")[number % 3]
                end = "failed" if number % 100 == 0 else "completed"
                described = {
                    "name": f"{kind}-{number % 7}",
                    # A tree with ten children per span.
                    "parent_step_id": steps[number // 10] if number else None,
                }
                yield row(f"{kind}_started", step, input="x" * content, **described)
                usage = {"input_tokens": 1, "output_tokens": 1}
                yield row(f"{kind}_{end}", step, output="y" * content, usage=usage, **described)
            yield row("run_completed")

        with closing(sqlite3.connect(path)) as connection, connection:
            connection.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)", rows())

        start = time.perf_counter()
        trace = load_trace(storage, run.id)
        metrics = compute_metrics(trace)
        report = diagnose(trace)
        exports = [path.with_suffix(f".{format}") for format in ExportFormat]
        for format, target in zip(ExportFormat, exports, strict=True):
            with target.open("w", encoding="utf-8") as output:
                write_trace(storage, run.id, output, format=format)
        assert time.perf_counter() - start < 60

        assert trace.issues == ()
        assert trace.event_count == 2 * spans + 2
        assert sum(1 for _ in trace.walk()) == spans
        assert metrics.llm.calls == len(range(0, spans, 3))
        assert len(report.failures) == spans // 100
        for target in exports:
            with target.open(encoding="utf-8") as source:
                assert read_trace(source).trace() == trace

        # Contents are not retained: there are 80 MB of them.
        del trace, metrics, report
        tracemalloc.start()
        try:
            load_trace(storage, run.id)
            assert tracemalloc.get_traced_memory()[1] < spans * content * 1.5
        finally:
            tracemalloc.stop()


def test_deep_chain_of_failures_is_diagnosed_quickly() -> None:
    run = AgentRun(agent_name="a", status="failed")
    steps = [uuid4() for _ in range(4000)]
    events = [
        new_event(
            run.id,
            "step_failed",
            step,
            sequence=number + 1,
            name=str(number),
            parent_step_id=str(steps[number - 1]) if number else None,
        )
        for number, step in enumerate(steps)
    ]
    trace = build_trace(run, events)
    start = time.perf_counter()
    report = diagnose(trace)
    assert time.perf_counter() - start < 4
    (origin,) = report.origins
    assert origin.path == tuple(map(str, range(4000)))


# Random histories

JUNK = (None, True, -1, 0, 1.5, 10**25, "", "x", "é\u2028\0", [], [1], {}, {"name": 5})


def random_history(rng: random.Random) -> tuple[AgentRun, list[TraceEvent]]:
    """Return a run with events in an arbitrary order and with arbitrary payloads."""
    metadata = {"framework": rng.choice(JUNK), "timing": rng.choice(JUNK)}
    status = rng.choice(list(RunStatus))
    run = AgentRun(agent_name="a", status=status, started_at=T0, metadata=metadata)
    steps = [UUID(int=rng.getrandbits(128)) for _ in range(rng.randint(1, 8))]
    parents = [*map(str, steps), str(UUID(int=0)), "invalid", None]
    fields = {
        "name": ["search", "ask"],
        "step_kind": ["agent", "handoff", "guardrail", "node"],
        "parent_step_id": parents,
        "model": [{"name": "m", "provider": "p"}, {"name": 1}],
        "usage": [
            {"input_tokens": 3, "output_tokens": 2},
            {"input_tokens": -1, "total_tokens": 7},
            {"input_tokens": 10**25, "output_tokens": True},
        ],
        "error": [{"type": "E", "message": "m", "category": "timeout"}, {"category": "other"}],
        "timing": [{"duration_seconds": 0.5}, {"duration_seconds": 1e308}],
        "cost": [{"amount": "0.1", "currency": "USD"}, {"amount": "x"}],
        "handled": [True],
        "cached": [True],
        "control_flow": [True],
        "tags": [["t"]],
    }
    sequence = 0
    events = []
    for _ in range(rng.randint(0, 30)):
        sequence += rng.choice([1, 1, 1, 2])
        names = rng.sample(sorted(fields), rng.randint(0, 6))
        event = TraceEvent(
            id=UUID(int=rng.getrandbits(128)),
            run_id=run.id,
            step_id=rng.choice([*steps, None]),
            sequence=sequence,
            event_type=rng.choice([*EventType, "llm_paused"]),
            timestamp=(T0 + timedelta(seconds=rng.uniform(-5, 50))).astimezone(
                timezone(timedelta(minutes=rng.randint(-600, 600)))
            ),
            payload={
                name: rng.choice(fields[name] if rng.random() < 0.8 else JUNK) for name in names
            },
        )
        events.append(event)
    return run, events


def test_random_histories() -> None:
    with SQLiteStorageBackend() as storage:
        failed = set()
        for seed in range(200):
            run, events = random_history(random.Random(seed))
            storage.save_run(run)
            for event in random.Random(seed).sample(events, len(events)):
                storage.save_event(event)

            trace = load_trace(storage, run.id)
            assert trace == build_trace(run, events), seed
            walked = [span.id for _, span in trace.walk()]
            assert len(walked) == len(set(walked)) == len(trace.spans), seed
            assert set(walked) == {span.id for span in trace.spans}, seed

            metrics, report = compute_metrics(trace), diagnose(trace)
            assert sum(sum(by_status.values()) for by_status in metrics.spans.values()) == len(
                trace.spans
            )
            assert sum(model.tokens.calls for model in metrics.models) == metrics.tokens.calls
            assert metrics.tokens.calls <= metrics.llm.calls
            assert {failure.span_id for failure in report.failures} == {
                span.id for span in trace.spans if span.status is SpanStatus.FAILED
            }
            assert not report.failures or any(failure.origin for failure in report.failures)
            if report.failures:
                failed.add(run.id)
            for format in ExportFormat:
                exported = read_trace(io.StringIO(export(storage, run.id, format)))
                assert (exported.run, exported.events) == (run, tuple(events)), seed
                assert exported.trace() == trace, seed
            assert tuple(iter_run_events(storage, run.id)) == tuple(events), seed

        assert len(failed) > 50
        found = storage.query_runs(RunQuery(has_failures=True, limit=1000)).runs
        assert failed <= {run.id for run in found}
