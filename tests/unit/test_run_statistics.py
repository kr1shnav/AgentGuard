"""Figures over many runs, computed in the database."""

import random
import sqlite3
from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

import pytest

from agentguard.core.enums import RunStatus
from agentguard.storage import (
    EventPosition,
    RunQuery,
    RunStatistics,
    SQLiteStorageBackend,
    StatisticsStorage,
    StorageNotFoundError,
)
from tests.unit.test_run_queries import START, add_event, add_run


@pytest.fixture
def storage():
    with SQLiteStorageBackend() as backend:
        yield backend


def test_empty_storage(storage) -> None:
    assert isinstance(storage, StatisticsStorage)
    assert storage.run_statistics(RunQuery()) == RunStatistics()
    assert storage.run_statistics(RunQuery()).duration.mean_seconds is None


def test_statistics_match_the_runs(storage) -> None:
    rng = random.Random(3)
    offsets = [timezone.utc, timezone(timedelta(hours=-9)), timezone(timedelta(hours=5.5))]
    for _ in range(300):
        started = START + timedelta(hours=rng.uniform(-100, 100))
        framework = rng.choice(["langgraph", "langchain", None, 7])
        add_run(
            storage,
            status=rng.choice(list(RunStatus)),
            agent_name=rng.choice("ab"),
            started_at=rng.choice([None, started.astimezone(rng.choice(offsets))]),
            finished_at=rng.choice([None, started + timedelta(seconds=rng.uniform(-5, 50))]),
            metadata={} if framework is None else {"framework": framework},
        )
    failed = RunQuery(statuses=["failed"])
    for query in (RunQuery(limit=1), RunQuery(agent_name="a", offset=5), failed):
        statistics = storage.run_statistics(query)
        runs = storage.query_runs(query.model_copy(update={"limit": 1000, "offset": 0})).runs

        def check(group, runs) -> None:
            assert group.total == len(runs)
            for status in RunStatus:
                count = sum(run.status is status for run in runs)
                assert group.by_status.get(status, 0) == count
            known = [
                (run.finished_at - run.started_at).total_seconds()
                for run in runs
                if run.started_at and run.finished_at and run.finished_at >= run.started_at
            ]
            assert group.duration.known == len(known)
            if known:
                assert group.duration.mean_seconds == pytest.approx(sum(known) / len(known))
                assert group.duration.min_seconds == pytest.approx(min(known))
                assert group.duration.max_seconds == pytest.approx(max(known))

        def framework_of(run):
            name = run.metadata.get("framework")
            return name if isinstance(name, str) else None

        def day_of(run):
            return run.started_at and run.started_at.astimezone(timezone.utc).date()

        check(statistics, runs)
        for groups, key in ((statistics.by_framework, framework_of), (statistics.by_day, day_of)):
            assert set(groups) == {key(run) for run in runs}
            for name, group in groups.items():
                check(group, [run for run in runs if key(run) == name])
        days = list(statistics.by_day)
        assert days[-1] is None
        assert days[:-1] == sorted(days[:-1])


def test_days_before_1970(storage) -> None:
    for moment in (datetime(1969, 12, 31, 23, 59), datetime(1969, 12, 30), datetime(1970, 1, 1)):
        add_run(storage, started_at=moment.replace(tzinfo=timezone.utc))
    assert list(storage.run_statistics(RunQuery()).by_day) == [
        date(1969, 12, 30),
        date(1969, 12, 31),
        date(1970, 1, 1),
    ]


def test_unreadable_values_are_unknown(tmp_path) -> None:
    path = tmp_path / "x.sqlite"
    with SQLiteStorageBackend(path) as storage:
        add_run(storage, seconds=1)
        connection = sqlite3.connect(path)
        with connection:
            connection.execute("UPDATE runs SET started_at = 'now', metadata = '{'")
        connection.close()
        statistics = storage.run_statistics(RunQuery())
    assert (statistics.total, statistics.duration.known) == (1, 0)
    assert list(statistics.by_day) == list(statistics.by_framework) == [None]


def test_event_position(storage) -> None:
    run_id = add_run(storage)
    assert storage.event_position(run_id) == EventPosition(count=0, last_sequence=None)
    add_event(storage, run_id, 7)
    assert storage.event_position(run_id) == EventPosition(count=1, last_sequence=7)
    add_event(storage, run_id, 3)
    assert storage.event_position(run_id) == EventPosition(count=2, last_sequence=7)
    with pytest.raises(StorageNotFoundError):
        storage.event_position(uuid4())
