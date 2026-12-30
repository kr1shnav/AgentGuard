import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone

import pytest

from agentguard.core import AgentRun, TraceEvent
from agentguard.storage import (
    SQLiteStorageBackend,
    StorageError,
    StorageNotFoundError,
    TransientStorageError,
)


def new_event(run: AgentRun, sequence: int = 1) -> TraceEvent:
    return TraceEvent(
        run_id=run.id,
        sequence=sequence,
        event_type="custom",
        timestamp=datetime.now(timezone.utc),
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


@pytest.fixture
def locked(path):
    """A stored run, while another connection prevents all access."""
    run = AgentRun(agent_name="a")
    with SQLiteStorageBackend(path, busy_timeout=0) as storage:
        storage.save_run(run)
        with closing(sqlite3.connect(path, isolation_level=None)) as other:
            other.execute("BEGIN EXCLUSIVE")
            yield storage, run, other


@pytest.mark.parametrize(
    "operation",
    [
        lambda storage, run: storage.save_run(run),
        lambda storage, run: storage.save_event(new_event(run)),
        lambda storage, run: storage.get_run(run.id),
        lambda storage, run: storage.get_events(run.id),
        lambda storage, run: storage.list_run_ids(),
        lambda storage, run: storage.delete_run(run.id),
        lambda storage, run: storage.clear(),
    ],
)
def test_locked_database_is_a_transient_failure_without_effect(locked, operation) -> None:
    storage, run, other = locked
    with pytest.raises(TransientStorageError, match="locked"):
        operation(storage, run)
    other.execute("ROLLBACK")
    assert storage.get_events(run.id) == ()
    operation(storage, run)


def test_lock_at_commit_is_transient_and_rolled_back(path) -> None:
    run, event = AgentRun(agent_name="a"), None
    with SQLiteStorageBackend(path, busy_timeout=0) as storage:
        storage.save_run(run)
        event = new_event(run)
        with closing(sqlite3.connect(path, isolation_level=None)) as reader:
            # A reader lets others write, but not commit.
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM runs").fetchall()
            with pytest.raises(TransientStorageError):
                storage.save_event(event)
            reader.execute("COMMIT")
        assert storage.get_events(run.id) == ()
        storage.save_event(event)
        assert storage.get_events(run.id) == (event,)


def test_other_failures_are_not_transient(path) -> None:
    run = AgentRun(agent_name="a")
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(run)
        event = new_event(run)
        storage.save_event(event)
        for failing, expected in (
            (lambda: storage.save_event(event), StorageError),
            (lambda: storage.save_event(new_event(AgentRun(agent_name="b"))), StorageNotFoundError),
        ):
            with pytest.raises(expected) as caught:
                failing()
            assert not isinstance(caught.value, TransientStorageError)


def test_busy_timeout_is_applied(path) -> None:
    SQLiteStorageBackend(path).close()
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        with SQLiteStorageBackend(path, busy_timeout=0.3) as storage:
            other.execute("BEGIN EXCLUSIVE")
            started = time.perf_counter()
            with pytest.raises(TransientStorageError):
                storage.list_run_ids()
            assert 0.2 < time.perf_counter() - started < 3


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_busy_timeout_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="busy_timeout"):
        SQLiteStorageBackend(busy_timeout=value)


def test_timeout_of_a_database_url_is_kept(path) -> None:
    with SQLiteStorageBackend(f"sqlite:///{path}?timeout=7") as storage:
        with storage._engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar() == 7000


def test_new_database_can_be_opened_by_many_at_once(path) -> None:
    for attempt in range(5):
        target = path.with_name(f"{attempt}.sqlite")
        barrier = threading.Barrier(6)

        def use_database() -> None:
            barrier.wait()
            with SQLiteStorageBackend(target) as storage:
                storage.save_run(AgentRun(agent_name="a"))

        with ThreadPoolExecutor(6) as pool:
            for result in [pool.submit(use_database) for _ in range(6)]:
                result.result()
        with SQLiteStorageBackend(target) as storage:
            assert len(storage.list_run_ids()) == 6
