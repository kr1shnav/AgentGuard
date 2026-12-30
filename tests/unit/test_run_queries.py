import logging
import random
import sqlite3
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import event

from agentguard.core import AgentRun
from agentguard.core.models import TraceEvent
from agentguard.storage import (
    QueryableStorage,
    RunQuery,
    RunSort,
    SQLiteStorageBackend,
    StorageBackend,
    StorageError,
    StorageNotFoundError,
)
from agentguard.storage._sqlite_query import INDEXES

UTC = timezone.utc
START = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.fixture
def storage() -> Iterator[SQLiteStorageBackend]:
    with SQLiteStorageBackend() as backend:
        yield backend


def add_run(
    storage: SQLiteStorageBackend,
    *events: tuple[str, dict[str, Any]],
    seconds: float | None = None,
    **values: Any,
) -> UUID:
    values = {"agent_name": "agent", "started_at": START, **values}
    if seconds is not None:
        values["finished_at"] = values["started_at"] + timedelta(seconds=seconds)
    run = AgentRun(**values)
    storage.save_run(run)
    for sequence, (event_type, payload) in enumerate(events, 1):
        add_event(storage, run.id, sequence, event_type, payload)
    return run.id


def add_event(
    storage: SQLiteStorageBackend,
    run_id: UUID,
    sequence: int,
    event_type: str = "custom",
    payload: dict[str, Any] | None = None,
) -> None:
    storage.save_event(
        TraceEvent(
            run_id=run_id,
            sequence=sequence,
            event_type=event_type,
            timestamp=START,
            payload=payload or {},
        )
    )


def ids(storage: SQLiteStorageBackend, **query: Any) -> list[UUID]:
    page = storage.query_runs(RunQuery(**query))
    assert page.total == len(page.runs)
    return [run.id for run in page.runs]


def found(storage: SQLiteStorageBackend, **query: Any) -> set[UUID]:
    return set(ids(storage, **query))


# Models and protocol


@pytest.mark.parametrize(
    "values",
    [
        {"limit": 0},
        {"limit": 1001},
        {"offset": -1},
        {"offset": 2**63},
        {"unknown": 1},
        {"statuses": ["nonsense"]},
        {"statuses": "failed"},
        {"frameworks": [""]},
        {"agent_name": ""},
        {"agent_name_contains": ""},
        {"started_from": datetime(2026, 1, 1)},
        {"started_before": datetime(2026, 1, 1)},
        {"started_from": START, "started_before": START - timedelta(microseconds=1)},
        {"min_duration": -1},
        {"min_duration": float("nan")},
        {"max_duration": float("inf")},
        {"min_duration": 2, "max_duration": 1},
        {"metadata": {"key": [1]}},
        {"metadata": {"key": {"nested": 1}}},
        {"metadata": {"key": float("nan")}},
        {"metadata": {"key": 2**63}},
        {"sort_by": "metadata"},
    ],
)
def test_invalid_queries_are_rejected(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunQuery(**values)


def test_query_is_frozen_and_has_documented_defaults() -> None:
    query = RunQuery()

    assert (query.sort_by, query.descending) == (RunSort.STARTED_AT, True)
    assert (query.limit, query.offset) == (50, 0)
    with pytest.raises(ValidationError):
        query.limit = 1


def test_querying_is_an_optional_extension_of_the_backend_protocol(
    storage: SQLiteStorageBackend,
) -> None:
    class ExistingBackend:
        def _unused(self, *_: object) -> None: ...

        save_run = save_event = get_run = get_events = _unused
        get_trace = list_run_ids = delete_run = clear = _unused

    assert isinstance(storage, QueryableStorage)
    assert isinstance(ExistingBackend(), StorageBackend)
    assert not isinstance(ExistingBackend(), QueryableStorage)


# Filters


def test_empty_storage(storage: SQLiteStorageBackend) -> None:
    page = storage.query_runs(RunQuery())

    assert (page.runs, page.total, page.has_more) == ((), 0, False)


def test_status_and_framework_filters(storage: SQLiteStorageBackend) -> None:
    failed = add_run(storage, status="failed", metadata={"framework": "langgraph"})
    completed = add_run(storage, status="completed", metadata={"framework": "langchain"})
    pending = add_run(storage)

    assert found(storage) == {failed, completed, pending}
    assert found(storage, statuses=["failed"]) == {failed}
    assert found(storage, statuses=["failed", "pending"]) == {failed, pending}
    assert found(storage, statuses=["cancelled"]) == set()
    assert found(storage, frameworks=["langgraph"]) == {failed}
    assert found(storage, frameworks=["langgraph", "langchain"]) == {failed, completed}


def test_agent_name_filters_are_literal(storage: SQLiteStorageBackend) -> None:
    percent = add_run(storage, agent_name="100%_done")
    plain = add_run(storage, agent_name="100 Xdone")
    slash = add_run(storage, agent_name="a/b\\c")
    unicode = add_run(storage, agent_name="Büro-エージェント🤖")

    assert found(storage, agent_name="100%_done") == {percent}
    assert found(storage, agent_name="100") == set()
    assert found(storage, agent_name_contains="100") == {percent, plain}
    assert found(storage, agent_name_contains="%") == {percent}
    assert found(storage, agent_name_contains="_") == {percent}
    assert found(storage, agent_name_contains="/") == {slash}
    assert found(storage, agent_name_contains="\\") == {slash}
    assert found(storage, agent_name_contains="DONE") == {percent, plain}
    assert found(storage, agent_name_contains="ント🤖") == {unicode}
    assert found(storage, agent_name="Büro-エージェント🤖") == {unicode}


def test_start_bounds_are_exact_to_the_microsecond_across_offsets(
    storage: SQLiteStorageBackend,
) -> None:
    zones = [
        UTC,
        timezone(timedelta(hours=5, minutes=30)),
        timezone(-timedelta(hours=9, minutes=30)),
        timezone(timedelta(hours=23, minutes=59)),
        timezone(-timedelta(hours=4, minutes=56, seconds=2)),
    ]
    moments = [
        START - timedelta(microseconds=1),  # Rounds up to START in milliseconds.
        START,
        START + timedelta(microseconds=1),
        START + timedelta(microseconds=999_999),
        datetime(1969, 12, 31, 23, 59, 59, 999_999, tzinfo=UTC),
    ]
    stored = {
        add_run(storage, started_at=moment.astimezone(zone)): moment
        for moment in moments
        for zone in zones
    }
    never_started = add_run(storage, started_at=None)

    for bound in moments:
        for zone in zones:
            local = bound.astimezone(zone)
            assert found(storage, started_from=local) == {
                run for run, moment in stored.items() if moment >= bound
            }
            assert found(storage, started_before=local) == {
                run for run, moment in stored.items() if moment < bound
            }
    ordered = ids(storage, descending=False)
    assert [stored[run] for run in ordered[:-1]] == sorted(stored.values())
    assert ordered[-1] == never_started


def test_duration_bounds_are_inclusive_and_exclude_unfinished_runs(
    storage: SQLiteStorageBackend,
) -> None:
    short = add_run(storage, seconds=0.1)
    # The same length with the end in another offset.
    zoned = add_run(
        storage,
        finished_at=(START + timedelta(seconds=0.1)).astimezone(timezone(timedelta(hours=-7))),
    )
    longer = add_run(storage, seconds=0.100001)
    instant = add_run(storage, seconds=0)
    add_run(storage)
    add_run(storage, started_at=None)
    add_run(storage, started_at=None, finished_at=START)

    assert found(storage, min_duration=0) == {short, zoned, longer, instant}
    assert found(storage, min_duration=0.1) == {short, zoned, longer}
    assert found(storage, max_duration=0.1) == {short, zoned, instant}
    assert found(storage, min_duration=0.1, max_duration=0.1) == {short, zoned}
    assert found(storage, max_duration=1e300) == {short, zoned, longer, instant}
    assert found(storage, min_duration=1e300) == set()


def test_failure_filter(storage: SQLiteStorageBackend) -> None:
    failing = {
        add_run(storage, status="failed"),
        add_run(storage, status="timed_out"),
        add_run(storage, ("run_failed", {})),
        add_run(storage, ("llm_failed", {"control_flow": False})),
        add_run(storage, ("tool_failed", {"handled": True}), status="completed"),
        add_run(storage, ("step_failed", {"control_flow": True}), ("step_failed", {})),
        # Only the boolean marks control flow.
        add_run(storage, ("step_failed", {"control_flow": 1})),
    }
    succeeding = {
        add_run(storage, status="cancelled"),
        add_run(storage, ("run_started", {}), ("run_completed", {}), status="completed"),
        add_run(storage, ("step_failed", {"control_flow": True})),
        add_run(storage, ("custom", {"name": "step_failed"})),
    }

    assert found(storage, has_failures=True) == failing
    assert found(storage, has_failures=False) == succeeding


def test_tool_and_model_filters(storage: SQLiteStorageBackend) -> None:
    search = add_run(storage, ("tool_started", {"name": "search"}), ("tool_failed", {}))
    ended = add_run(storage, ("tool_completed", {"name": "search"}))
    model = add_run(storage, ("llm_completed", {"name": "search", "model": {"name": "m-1"}}))
    add_run(storage, ("step_started", {"name": "search", "model": {"name": "m-1"}}))
    add_run(storage, ("llm_started", {"model": "m-1"}), ("tool_started", {"name": None}))

    assert found(storage, tool_name="search") == {search, ended}
    assert found(storage, tool_name="sear") == set()
    assert found(storage, model_name="m-1") == {model}
    assert found(storage, tool_name="search", model_name="m-1") == set()


def test_metadata_values_are_compared_with_their_type(storage: SQLiteStorageBackend) -> None:
    values = [True, False, 1, 0, 1.5, "1", "true", "", "é🤖", None, 2**63 - 1]
    runs = [add_run(storage, metadata={"key": value}) for value in values]
    real = add_run(storage, metadata={"key": 1.0})
    add_run(storage)
    add_run(storage, metadata={"key": [1]})
    add_run(storage, metadata={"key": {"key": 1}, "other": "1"})

    for value, run in zip(values, runs, strict=True):
        expected = {run, real} if value == 1 and value is not True else {run}
        assert found(storage, metadata={"key": value}) == expected, value
    assert found(storage, metadata={"missing": None}) == set()


@pytest.mark.parametrize(
    "key",
    ['a"b', "a\\b", "a.b", "$", "$[0]", "[0]", "a'b", "", " ", "é", "🤖", "x\ny", "') OR 1=1 --"],
)
def test_metadata_keys_are_literal(storage: SQLiteStorageBackend, key: str) -> None:
    run = add_run(storage, metadata={key: "yes", "z": "no"})
    add_run(storage, metadata={"z": "yes", "a": {"b": "yes"}})

    assert found(storage, metadata={key: "yes"}) == {run}
    assert found(storage, metadata={key: "no"}) == set()
    assert found(storage, metadata={key: "yes", "z": "no"}) == {run}


@pytest.mark.parametrize(
    "text", ["' OR '1'='1", "x'); DROP TABLE runs; --", '" OR ""="', "?", ":a"]
)
def test_values_cannot_inject_sql(storage: SQLiteStorageBackend, text: str) -> None:
    add_run(storage, ("tool_started", {"name": "t"}), metadata={"framework": "f"})

    for query in (
        {"agent_name": text},
        {"agent_name_contains": text},
        {"frameworks": [text]},
        {"tool_name": text},
        {"model_name": text},
        {"metadata": {text: text}},
    ):
        assert found(storage, **query) == set()
    assert len(ids(storage)) == 1

    run = add_run(storage, ("tool_started", {"name": text}), agent_name=text)
    assert found(storage, agent_name=text, agent_name_contains=text, tool_name=text) == {run}


def test_random_combinations_match_a_reference_implementation(
    storage: SQLiteStorageBackend,
) -> None:
    rng = random.Random(7)
    stored: list[tuple[AgentRun, set[str], bool]] = []
    for _ in range(150):
        started = START + timedelta(seconds=rng.randrange(20)) if rng.random() < 0.9 else None
        finished = (
            started + timedelta(seconds=rng.randrange(5))
            if started and rng.random() < 0.8
            else None
        )
        run = AgentRun(
            agent_name=rng.choice(["alpha", "beta", "alphabet"]),
            status=rng.choice(["completed", "failed", "running"]),
            started_at=started,
            finished_at=finished,
            metadata={"framework": rng.choice(["x", "y"]), "n": rng.choice([1, True, "1"])},
        )
        storage.save_run(run)
        tools = {tool for tool in ("t1", "t2") if rng.random() < 0.5}
        broken = rng.random() < 0.2
        for sequence, tool in enumerate(sorted(tools), 1):
            add_event(storage, run.id, sequence, "tool_started", {"name": tool})
        if broken:
            add_event(storage, run.id, 9, "llm_failed")
        stored.append((run, tools, broken or run.status == "failed"))

    def length(run: AgentRun) -> float | None:
        if run.started_at is None or run.finished_at is None:
            return None
        return (run.finished_at - run.started_at).total_seconds()

    bound = START + timedelta(seconds=10)
    filters: dict[str, tuple[Any, Any]] = {
        "statuses": (["failed", "running"], lambda r, t, f: r.status in ("failed", "running")),
        "frameworks": (["x"], lambda r, t, f: r.metadata["framework"] == "x"),
        "agent_name": ("alpha", lambda r, t, f: r.agent_name == "alpha"),
        "agent_name_contains": ("alpha", lambda r, t, f: "alpha" in r.agent_name),
        "started_from": (bound, lambda r, t, f: r.started_at and r.started_at >= bound),
        "started_before": (
            bound + timedelta(seconds=5),
            lambda r, t, f: r.started_at and r.started_at < bound + timedelta(seconds=5),
        ),
        "min_duration": (1, lambda r, t, f: length(r) is not None and length(r) >= 1),
        "max_duration": (3, lambda r, t, f: length(r) is not None and length(r) <= 3),
        "has_failures": (False, lambda r, t, f: not f),
        "tool_name": ("t1", lambda r, t, f: "t1" in t),
        "metadata": (
            {"n": 1},
            lambda r, t, f: r.metadata["n"] == 1 and r.metadata["n"] is not True,
        ),
    }
    keys = {
        RunSort.STARTED_AT: lambda r: r.started_at,
        RunSort.DURATION: length,
        RunSort.AGENT_NAME: lambda r: r.agent_name,
        RunSort.STATUS: lambda r: str(r.status),
    }
    matched = 0
    for _ in range(300):
        chosen = rng.sample(sorted(filters), rng.randrange(5))
        sort_by, descending = rng.choice(list(RunSort)), rng.random() < 0.5
        runs = [e[0] for e in stored if all(filters[name][1](*e) for name in chosen)]
        key = keys[sort_by]
        known = sorted(
            (run for run in runs if key(run) is not None),
            key=lambda run: (key(run), str(run.id)),
            reverse=descending,
        )
        unknown = sorted(
            (run for run in runs if key(run) is None), key=lambda r: str(r.id), reverse=descending
        )
        page = storage.query_runs(
            RunQuery(
                sort_by=sort_by,
                descending=descending,
                limit=1000,
                **{name: filters[name][0] for name in chosen},
            )
        )
        assert list(page.runs) == known + unknown, (chosen, sort_by, descending)
        assert page.total == len(runs)
        matched += len(runs)
    assert matched


# Order and pages


@pytest.mark.parametrize("sort_by", list(RunSort))
@pytest.mark.parametrize("descending", [True, False])
def test_pages_have_no_overlaps_or_gaps(
    storage: SQLiteStorageBackend, sort_by: RunSort, descending: bool
) -> None:
    # All sort keys are equal or missing, so only the ID separates the runs.
    stored = {add_run(storage, seconds=1) for _ in range(12)}
    stored |= {add_run(storage, started_at=None) for _ in range(5)}

    seen: list[UUID] = []
    while True:
        page = storage.query_runs(
            RunQuery(sort_by=sort_by, descending=descending, limit=5, offset=len(seen))
        )
        assert page.total == 17
        seen += [run.id for run in page.runs]
        if not page.has_more:
            break
    assert len(seen) == 17
    assert set(seen) == stored


def test_page_beyond_the_end_keeps_the_total(storage: SQLiteStorageBackend) -> None:
    add_run(storage)

    page = storage.query_runs(RunQuery(offset=2**63 - 1))

    assert (page.runs, page.total, page.has_more) == ((), 1, False)


def test_large_result(storage: SQLiteStorageBackend) -> None:
    runs = [
        {"id": str(uuid4()), "agent_name": "bulk", "status": "completed", "metadata": "{}"}
        for _ in range(3000)
    ]
    with storage._engine.begin() as connection:
        connection.execute(storage._runs.insert(), runs)

    page = storage.query_runs(RunQuery(limit=1000, offset=2000))

    assert (len(page.runs), page.total, page.has_more) == (1000, 3000, False)


def test_page_and_total_come_from_one_state(tmp_path: Path) -> None:
    database = tmp_path / "runs.sqlite"
    with SQLiteStorageBackend(database) as storage:
        # In WAL mode the writer can commit during the read.
        with sqlite3.connect(database) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
        connection.close()
        add_run(storage)
        with SQLiteStorageBackend(database) as writer:

            def write(_c: Any, _cursor: Any, statement: str, *_: Any) -> None:
                if "count(" in statement:
                    add_run(writer)

            event.listen(storage._engine, "after_cursor_execute", write)
            page = storage.query_runs(RunQuery())
            event.remove(storage._engine, "after_cursor_execute", write)

        assert (len(page.runs), page.total) == (1, 1)
        assert storage.query_runs(RunQuery()).total == 2


def test_results_are_isolated(storage: SQLiteStorageBackend) -> None:
    add_run(storage, metadata={"nested": {"value": 1}})

    storage.query_runs(RunQuery()).runs[0].metadata["nested"]["value"] = 2

    assert storage.query_runs(RunQuery()).runs[0].metadata["nested"]["value"] == 1


# Damaged records


@pytest.mark.parametrize("text", ["{broken", "", "[1]", "1", "null"])
def test_malformed_json_does_not_break_queries(
    storage: SQLiteStorageBackend, text: str, caplog: pytest.LogCaptureFixture
) -> None:
    good = add_run(
        storage,
        ("tool_started", {"name": "t"}),
        ("llm_started", {"model": {"name": "m"}}),
        metadata={"framework": "f", "k": None},
    )
    bad = add_run(storage, ("tool_failed", {}), ("llm_failed", {}))
    with storage._engine.begin() as connection:
        connection.exec_driver_sql("UPDATE runs SET metadata=? WHERE id=?", (text, str(bad)))
        connection.exec_driver_sql("UPDATE events SET payload=? WHERE run_id=?", (text, str(bad)))

    with caplog.at_level(logging.WARNING):
        page = storage.query_runs(RunQuery())
    assert {run.id: run.metadata for run in page.runs}[bad] == {}
    assert str(bad) in caplog.text
    assert found(storage, frameworks=["f"]) == {good}
    assert found(storage, metadata={"k": None}) == {good}
    assert found(storage, tool_name="t") == {good}
    assert found(storage, model_name="m") == {good}
    assert found(storage, has_failures=True) == {bad}


def test_unreadable_timestamps_do_not_match(storage: SQLiteStorageBackend) -> None:
    good, bad = add_run(storage, seconds=1), add_run(storage, seconds=1)
    with storage._engine.begin() as connection:
        connection.exec_driver_sql("UPDATE runs SET started_at='now' WHERE id=?", (str(bad),))

    assert found(storage, started_from=START) == {good}
    assert found(storage, min_duration=0) == {good}
    with pytest.raises(StorageError):
        storage.query_runs(RunQuery())


def test_nan_in_payload_and_metadata_does_not_hide_a_run(storage: SQLiteStorageBackend) -> None:
    if sqlite3.sqlite_version_info < (3, 42):
        pytest.skip("this SQLite version cannot read NaN")
    run = add_run(
        storage,
        ("tool_started", {"name": "t", "score": float("nan")}),
        metadata={"framework": "f", "score": float("inf")},
    )

    assert found(storage, frameworks=["f"], tool_name="t", metadata={"framework": "f"}) == {run}


# Event iteration


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7, 8, 500])
def test_iter_events_matches_get_events(storage: SQLiteStorageBackend, batch_size: int) -> None:
    run = add_run(storage)
    add_event(storage, add_run(storage), 1)
    for sequence in (9, 1, 2, 5, 3, 40, 12):
        add_event(storage, run, sequence, payload={"n": sequence})

    events = storage.get_events(run)

    assert tuple(storage.iter_events(run, batch_size=batch_size)) == events
    assert tuple(storage.iter_events(run, after_sequence=5, batch_size=batch_size)) == events[4:]
    assert list(storage.iter_events(run, after_sequence=40, batch_size=batch_size)) == []


def test_iter_events_includes_sequence_zero(storage: SQLiteStorageBackend) -> None:
    run = add_run(storage)
    add_event(storage, run, 0)

    assert list(storage.iter_events(run, after_sequence=0)) == []
    assert len(list(storage.iter_events(run))) == 1


def test_iter_events_fails_on_the_call(storage: SQLiteStorageBackend) -> None:
    with pytest.raises(StorageNotFoundError):
        storage.iter_events(uuid4())
    with pytest.raises(ValueError, match="batch_size"):
        storage.iter_events(add_run(storage), batch_size=0)


def test_iter_events_reports_a_run_deleted_meanwhile(storage: SQLiteStorageBackend) -> None:
    run = add_run(storage, *[("custom", {})] * 4)
    events = storage.iter_events(run, batch_size=2)
    next(events)
    storage.delete_run(run)

    with pytest.raises(StorageNotFoundError, match="deleted"):
        list(events)


def test_iter_events_reports_a_malformed_event(storage: SQLiteStorageBackend) -> None:
    run = add_run(storage, ("custom", {}))
    with storage._engine.begin() as connection:
        connection.exec_driver_sql("UPDATE events SET payload='{'")

    with pytest.raises(StorageError):
        list(storage.iter_events(run))


def test_writers_are_not_blocked_during_iteration(tmp_path: Path) -> None:
    database = tmp_path / "runs.sqlite"
    with SQLiteStorageBackend(database) as storage, SQLiteStorageBackend(database) as other:
        run = add_run(storage, *[("custom", {})] * 6)
        events = storage.iter_events(run, batch_size=2)
        seen = [event.sequence for event in islice(events, 3)]
        # A lock or an open read transaction would make this fail.
        with sqlite3.connect(database, timeout=0) as connection:
            connection.execute("BEGIN EXCLUSIVE")
        connection.close()
        add_event(other, run, 7)
        add_event(storage, run, 8)
        seen += [event.sequence for event in events]

        assert seen == list(range(1, 9))
        assert found(other, agent_name="agent") == {run}


# Indexes


def index_names(database: Path) -> set[str]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
    connection.close()
    return {name for (name,) in rows}


def drop_indexes(database: Path) -> None:
    """Give the database the schema of the versions without query indexes."""
    with sqlite3.connect(database) as connection:
        for name in INDEXES:
            connection.execute(f"DROP INDEX {name}")
    connection.close()


@pytest.fixture
def old_database(tmp_path: Path) -> tuple[Path, set[UUID]]:
    database = tmp_path / "old.sqlite"
    with SQLiteStorageBackend(database) as storage:
        runs = {add_run(storage, ("tool_failed", {})), add_run(storage, ("run_failed", {}))}
        add_run(storage, started_at=None)
    drop_indexes(database)
    return database, runs


def test_old_database_gains_indexes_without_other_changes(
    old_database: tuple[Path, set[UUID]],
) -> None:
    database, runs = old_database
    with SQLiteStorageBackend(database) as storage:
        assert INDEXES.keys() <= index_names(database)
        indexed = storage.query_runs(RunQuery(has_failures=True, started_from=START))
        drop_indexes(database)
        assert storage.query_runs(RunQuery(has_failures=True, started_from=START)) == indexed
        assert {run.id for run in indexed.runs} == runs


def test_read_only_database_without_indexes_can_be_opened(
    old_database: tuple[Path, set[UUID]],
) -> None:
    database, runs = old_database
    with SQLiteStorageBackend(f"sqlite:///file:{database.as_posix()}?mode=ro&uri=true") as storage:
        assert found(storage, has_failures=True) == runs
        with pytest.raises(StorageError):
            storage.save_run(AgentRun(agent_name="agent"))
    assert not INDEXES.keys() & index_names(database)


def test_database_locked_by_a_writer_is_opened_without_waiting(
    old_database: tuple[Path, set[UUID]],
) -> None:
    database, runs = old_database
    writer = sqlite3.connect(database, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    started = time.monotonic()
    with SQLiteStorageBackend(database) as storage:
        assert time.monotonic() - started < 2
        assert found(storage, has_failures=True) == runs
        writer.execute("ROLLBACK")
        writer.close()
        assert not INDEXES.keys() & index_names(database)
        # Later writes wait for locks as before.
        with storage._engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one() == 5000
    with SQLiteStorageBackend(database):
        assert INDEXES.keys() <= index_names(database)


@pytest.mark.parametrize("text", ["now", "", "garbage", "2460000.5", "2026-99-99T00:00:00+00:00"])
def test_indexes_accept_any_stored_timestamp(tmp_path: Path, text: str) -> None:
    database = tmp_path / "runs.sqlite"
    with SQLiteStorageBackend(database) as storage:
        run = add_run(storage)
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE runs SET started_at = ?", (text,))
    connection.close()
    drop_indexes(database)

    with SQLiteStorageBackend(database) as storage:
        assert INDEXES.keys() <= index_names(database)
        assert storage.list_run_ids() == (run,)


@pytest.mark.parametrize(
    ("values", "index"),
    [
        ({}, "ix_runs_started_at_us"),
        ({"descending": False}, "ix_runs_started_at_us"),
        ({"started_from": START, "started_before": START}, "ix_runs_started_at_us"),
        ({"has_failures": True}, "ix_events_failed_run_id"),
        ({"has_failures": False}, "ix_events_failed_run_id"),
    ],
)
def test_query_plans_use_the_indexes(
    storage: SQLiteStorageBackend, values: dict[str, Any], index: str
) -> None:
    add_run(storage)
    executed: list[tuple[str, Any]] = []

    def record(_c: Any, _cursor: Any, statement: str, parameters: Any, *_: Any) -> None:
        executed.append((statement, parameters))

    event.listen(storage._engine, "before_cursor_execute", record)
    storage.query_runs(RunQuery(**values))
    event.remove(storage._engine, "before_cursor_execute", record)

    page, parameters = executed[-1]
    with storage._engine.connect() as connection:
        plan = connection.exec_driver_sql(f"EXPLAIN QUERY PLAN {page}", parameters).all()
    details = " | ".join(row[3] for row in plan)
    assert index in details
    if index == "ix_runs_started_at_us":
        assert "TEMP B-TREE" not in details
