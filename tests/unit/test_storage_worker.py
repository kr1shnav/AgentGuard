"""Grouping, failures, and lifecycle of the thread behind asynchronous storage."""

import asyncio
import gc
import logging
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import CancelledError, Future
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

import agentguard
from agentguard.core import AgentRun, TraceEvent
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    RetryPolicy,
    SQLiteStorageBackend,
    StorageClosedError,
    StorageError,
    StorageNotFoundError,
    StorageQueueFullError,
    TransientStorageError,
)
from agentguard.storage._worker import Job

WAIT = 20


def new_event(run: AgentRun, sequence: int = 1, **values) -> TraceEvent:
    values.setdefault("event_type", "custom")
    return TraceEvent(
        run_id=run.id, sequence=sequence, timestamp=datetime.now(timezone.utc), **values
    )


def wait_until(condition) -> None:
    deadline = time.monotonic() + WAIT
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.002)


@contextmanager
def busy(storage: AsyncSQLiteStorageBackend):
    """Occupy the storage thread, so that jobs submitted meanwhile wait."""
    started, release = threading.Event(), threading.Event()

    def action(_) -> None:
        started.set()
        release.wait(WAIT)

    storage._worker.submit(Job(action=action))
    del storage  # so that a test can drop the last reference
    assert started.wait(WAIT)
    try:
        yield release
    finally:
        release.set()


def sequences(storage: AsyncSQLiteStorageBackend, run: AgentRun) -> list[int]:
    return [event.sequence for event in asyncio.run(storage.get_events(run.id))]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


@pytest.fixture
def run(path) -> AgentRun:
    """A run which is stored in the file."""
    result = AgentRun(agent_name="a")
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(result)
    return result


@pytest.fixture
def make(path):
    """Create backends that are closed at the end."""
    created = []

    def create(**options) -> AsyncSQLiteStorageBackend:
        storage = AsyncSQLiteStorageBackend(path, **options)
        created.append(storage)
        return storage

    yield create
    for storage in created:
        asyncio.run(storage.close())


@pytest.fixture
def other(path):
    """Another connection to the file."""
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        yield connection


# Groups


def test_waiting_writes_share_transactions(make, run) -> None:
    storage = make(batch_size=10)
    with busy(storage):
        futures = [storage.submit_event(new_event(run, n)) for n in range(1, 26)]
        assert storage.stats.pending == 25
    for future in futures:
        assert future.result(WAIT) is None
    stats = storage.stats
    assert (stats.pending, stats.written, stats.failed, stats.transactions) == (0, 25, 0, 3)
    assert sequences(storage, run) == list(range(1, 26))


def test_large_batch_is_one_transaction(make, run) -> None:
    storage = make(batch_size=2)
    asyncio.run(storage.save_events([new_event(run, n) for n in range(1, 11)]))
    assert (storage.stats.written, storage.stats.transactions) == (10, 1)


def test_reads_see_exactly_the_writes_submitted_before(make, run) -> None:
    async def main() -> None:
        with busy(storage):
            tasks = []
            for n in range(1, 4):
                tasks.append(asyncio.create_task(storage.save_event(new_event(run, n))))
                tasks.append(asyncio.create_task(storage.get_events(run.id)))
            await asyncio.sleep(0)
        results = await asyncio.gather(*tasks)
        assert [len(events) for events in results[1::2]] == [1, 2, 3]

    storage = make()
    asyncio.run(main())


def test_records_are_stored_in_order_within_a_group(make) -> None:
    storage = make()
    run = AgentRun(agent_name="first")
    with busy(storage):
        early = storage.submit_event(new_event(run, 1))
        storage.submit_run(run)
        event = storage.submit_event(new_event(run, 2))
        storage.submit_run(run.model_copy(update={"agent_name": "last"}))
    event.result(WAIT)
    with pytest.raises(StorageNotFoundError):
        early.result(WAIT)
    assert asyncio.run(storage.get_run(run.id)).agent_name == "last"
    assert sequences(storage, run) == [2]


def test_values_are_taken_at_submission(make, run) -> None:
    storage = make()
    event = new_event(run, payload={"items": [1]})
    changed = AgentRun(agent_name="b", metadata={"x": 1})
    with busy(storage):
        storage.submit_event(event)
        storage.submit_run(changed)
        event.payload["items"].append(2)
        changed.metadata["x"] = 2
        changed.agent_name = "c"
    (stored,) = asyncio.run(storage.get_events(run.id))
    assert stored.payload == {"items": [1]}
    found = asyncio.run(storage.get_run(changed.id))
    assert (found.agent_name, found.metadata) == ("b", {"x": 1})


# Failures


def failing_events(run: AgentRun, stored: TraceEvent) -> list[TraceEvent]:
    return [
        stored,
        new_event(run, stored.sequence),
        new_event(AgentRun(agent_name="unknown")),
        new_event(run, 100, payload={"x": "\ud800"}),
        new_event(run, 2**70),
    ]


def test_invalid_records_fail_alone_and_as_with_the_synchronous_backend(make, run, path) -> None:
    stored = new_event(run, 1)
    with SQLiteStorageBackend(path) as sync:
        sync.save_event(stored)
        expected = []
        for event in failing_events(run, stored):
            with pytest.raises(Exception) as caught:
                sync.save_event(event)
            expected.append(caught.value)

        storage = make()
        bad = failing_events(run, stored)
        with busy(storage):
            futures = []
            for n, event in enumerate(bad, start=2):
                futures.append(storage.submit_event(event))
                storage.submit_event(new_event(run, n))
        together = [future.exception(WAIT) for future in futures]
        assert sequences(storage, run) == [1, 2, 3, 4, 5, 6]
        alone = [storage.submit_event(event).exception(WAIT) for event in bad]
        messages = []
        for event in bad:
            with pytest.raises(Exception) as caught:
                sync.save_event(event)
            messages.append(str(caught.value))
        for errors in (together, alone):
            assert [type(error) for error in errors] == [type(error) for error in expected]
            assert [str(error) for error in errors] == messages
        assert storage.stats.failed == 10
        assert storage.stats.written == 5


def test_batch_with_an_invalid_event_is_not_stored(make, run) -> None:
    async def main() -> None:
        with busy(storage):
            tasks = [
                asyncio.create_task(storage.save_events([new_event(run, 1), new_event(run, 2)])),
                asyncio.create_task(storage.save_events([new_event(run, 3), new_event(run, 1)])),
                asyncio.create_task(storage.save_event(new_event(run, 4))),
            ]
            await asyncio.sleep(0)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert [type(result) for result in results] == [type(None), StorageError, type(None)]
        assert str(results[1]) == "failed to save events"

    storage = make()
    asyncio.run(main())
    assert sequences(storage, run) == [1, 2, 4]


def test_transaction_aborted_by_sqlite_fails_as_a_whole(make, run, other) -> None:
    other.execute(
        "CREATE TRIGGER abort_all BEFORE INSERT ON events WHEN NEW.event_type = 'abort' "
        "BEGIN SELECT RAISE(ROLLBACK, 'aborted'); END"
    )
    storage = make()
    with busy(storage):
        futures = [
            storage.submit_event(new_event(run, 1)),
            storage.submit_event(new_event(run, 2, event_type="abort")),
            storage.submit_event(new_event(run, 3)),
        ]
    for future in futures:
        assert type(future.exception(WAIT)) is StorageError
    assert sequences(storage, run) == []
    assert (storage.stats.failed, storage.stats.written) == (3, 0)


def test_content_that_cannot_be_stored_fails_at_submission(make, run) -> None:
    storage = make()
    event = new_event(run, payload={"x": object()})
    message = f"failed to save event {event.id}"
    with pytest.raises(StorageError, match=message):
        storage.submit_event(event)
    with pytest.raises(StorageError, match=message):
        asyncio.run(storage.save_event(event))
    with pytest.raises(StorageError, match="failed to save events"):
        asyncio.run(storage.save_events([new_event(run), event]))
    assert sequences(storage, run) == []


def test_failures_are_logged_without_content(make, run, caplog) -> None:
    storage = make()
    event = new_event(run, payload={"x": "secret"})
    with caplog.at_level(logging.WARNING, "agentguard"):
        storage.submit_event(event).result(WAIT)
        assert not caplog.records
        storage.submit_event(event).exception(WAIT)
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert str(event.id) in record.getMessage()
    assert "StorageError (IntegrityError)" in record.getMessage()
    assert "secret" not in caplog.text


# Repetition


def test_group_is_repeated_while_the_database_is_locked(make, run, other) -> None:
    storage = make(busy_timeout=0, retry=RetryPolicy(1000, 0.005, 1, 1))
    with busy(storage):
        other.execute("BEGIN IMMEDIATE")
        futures = [storage.submit_event(new_event(run, n)) for n in range(1, 6)]
    wait_until(lambda: storage.stats.retries >= 2)
    assert not any(future.done() for future in futures)
    other.execute("ROLLBACK")
    for future in futures:
        future.result(WAIT)
    assert storage.stats.transactions == 1
    assert sequences(storage, run) == [1, 2, 3, 4, 5]


def test_lock_at_commit_is_repeated_without_duplicates(make, run, other) -> None:
    storage = make(busy_timeout=0, retry=RetryPolicy(1000, 0.005, 1, 1))
    asyncio.run(storage.open())
    other.execute("BEGIN")
    other.execute("SELECT * FROM runs").fetchall()
    futures = [storage.submit_event(new_event(run, n)) for n in range(1, 6)]
    wait_until(lambda: storage.stats.retries >= 2)
    other.execute("COMMIT")
    for future in futures:
        future.result(WAIT)
    assert sequences(storage, run) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("attempts", [1, 3])
def test_attempts_are_limited(make, run, other, attempts) -> None:
    storage = make(busy_timeout=0, retry=RetryPolicy(attempts, 0))
    events = [new_event(run, 1), new_event(run, 2)]
    with busy(storage):
        other.execute("BEGIN IMMEDIATE")
        futures = [storage.submit_event(event) for event in events]
    for event, future in zip(events, futures, strict=True):
        error = future.exception(WAIT)
        assert type(error) is TransientStorageError
        assert str(error) == f"failed to save event {event.id}: the database is locked"
    assert (storage.stats.retries, storage.stats.failed) == (attempts - 1, 2)
    other.execute("ROLLBACK")
    asyncio.run(storage.save_events(events))
    assert sequences(storage, run) == [1, 2]


def test_opening_is_repeated_while_the_database_is_locked(make, path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        storage = make(busy_timeout=0, retry=RetryPolicy(1000, 0.005, 1, 1))
        future = storage.submit_run(AgentRun(agent_name="a"))
        wait_until(lambda: storage.stats.retries >= 2)
        other.execute("ROLLBACK")
        future.result(WAIT)


# Capacity


def test_submission_waits_for_space(make, run) -> None:
    storage = make(capacity=2)
    done = threading.Event()

    def submit() -> None:
        storage.submit_event(new_event(run, 3))
        storage.submit_run(run)
        done.set()

    with busy(storage):
        storage.submit_event(new_event(run, 1))
        storage.submit_event(new_event(run, 2))
        thread = threading.Thread(target=submit)
        thread.start()
        assert not done.wait(0.05)
        assert storage.stats.pending == 2
    assert done.wait(WAIT)
    thread.join(WAIT)
    assert sequences(storage, run) == [1, 2, 3]


def test_full_queue_can_raise_for_submitted_events_only(make, run) -> None:
    async def main() -> None:
        with busy(storage) as release:
            storage.submit_event(new_event(run, 1))
            waiting = asyncio.create_task(storage.save_event(new_event(run, 2)))
            await asyncio.sleep(0)
            with pytest.raises(StorageQueueFullError):
                storage.submit_event(new_event(run, 9))
            another = asyncio.create_task(storage.save_event(new_event(run, 3)))
            await asyncio.sleep(0)
            assert storage.stats.pending == 3
            submitted = asyncio.create_task(asyncio.to_thread(storage.submit_run, run))
            await asyncio.sleep(0.05)
            assert not submitted.done()
            release.set()
            await asyncio.gather(waiting, another, submitted)

    storage = make(capacity=2, overflow="raise")
    asyncio.run(main())
    assert sequences(storage, run) == [1, 2, 3]
    assert storage.stats.failed == 0


def test_withdrawn_events_make_space(make, run) -> None:
    storage = make(capacity=1, overflow="raise")
    with busy(storage):
        future = storage.submit_event(new_event(run, 1))
        with pytest.raises(StorageQueueFullError):
            storage.submit_event(new_event(run, 2))
        assert future.cancel()
        assert storage.stats.pending == 0
        storage.submit_event(new_event(run, 3))
    assert sequences(storage, run) == [3]
    assert (storage.stats.pending, storage.stats.written) == (0, 1)


# Callbacks in the storage thread


def test_callbacks_can_submit_but_not_wait(make, run) -> None:
    storage = make(capacity=1)
    outcomes: Future[list] = Future()

    def callback(_) -> None:
        found = [storage.submit_event(new_event(run, 2))]
        for submit in (
            lambda: storage.submit_event(new_event(run, 3)),
            lambda: storage.submit_run(run),
            lambda: asyncio.run(storage.save_event(new_event(run, 4))),
            lambda: asyncio.run(storage.flush()),
            lambda: asyncio.run(storage.close()),
        ):
            try:
                submit()
            except StorageError as exc:
                found.append(type(exc))
        outcomes.set_result(found)

    with busy(storage):
        storage.submit_event(new_event(run, 1)).add_done_callback(callback)
    accepted, *errors = outcomes.result(WAIT)
    assert errors == [StorageQueueFullError] * 2 + [StorageError] * 3
    accepted.result(WAIT)
    assert sequences(storage, run) == [1, 2]


@pytest.mark.parametrize("error", [ValueError, SystemExit, KeyboardInterrupt])
def test_failing_callbacks_do_not_stop_the_thread(make, run, error) -> None:
    def callback(_) -> None:
        raise error

    storage = make()
    with busy(storage):
        storage.submit_event(new_event(run, 1)).add_done_callback(callback)
        after = storage.submit_event(new_event(run, 2))
    after.result(WAIT)
    assert sequences(storage, run) == [1, 2]


# Cancellation


def test_cancelled_operation_is_withdrawn_unless_it_started(make, run) -> None:
    async def main() -> None:
        with busy(storage):
            tasks = [
                asyncio.create_task(storage.save_event(new_event(run, n))) for n in range(1, 4)
            ]
            await asyncio.sleep(0)
            tasks[1].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[1]
            assert storage.stats.pending == 2
        await asyncio.gather(tasks[0], tasks[2])

        started, release = threading.Event(), threading.Event()
        write = SQLiteStorageBackend._write_group

        def slow(self, writes):
            started.set()
            release.wait(WAIT)
            return write(self, writes)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SQLiteStorageBackend, "_write_group", slow)
            task = asyncio.create_task(storage.save_event(new_event(run, 4)))
            await asyncio.to_thread(started.wait, WAIT)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await storage.flush()

    storage = make()
    asyncio.run(main())
    assert sequences(storage, run) == [1, 3, 4]
    assert (storage.stats.pending, storage.stats.written, storage.stats.failed) == (0, 3, 0)


# Flushing and closing


def test_flush_waits_but_does_not_raise(make, run) -> None:
    storage = make()
    with busy(storage) as release:
        futures = [storage.submit_event(new_event(run, 1)) for _ in range(2)]
        threading.Timer(0.02, release.set).start()
        asyncio.run(storage.flush())
        assert all(future.done() for future in futures)
    assert type(futures[1].exception()) is StorageError


def test_close_completes_waiting_operations(make, run, path) -> None:
    async def main() -> None:
        with busy(storage) as release:
            futures = [storage.submit_event(new_event(run, n)) for n in range(1, 301)]
            closers = [asyncio.create_task(storage.close()) for _ in range(3)]
            await asyncio.sleep(0)
            assert storage.closed
            with pytest.raises(StorageClosedError):
                storage.submit_event(new_event(run, 999))
            closers[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await closers[0]
            assert not closers[1].done()
            from_another_loop = asyncio.create_task(
                asyncio.to_thread(lambda: asyncio.run(storage.close()))
            )
            await asyncio.sleep(0.02)
            release.set()
            await asyncio.gather(*closers[1:], from_another_loop)
        assert all(future.done() and not future.exception() for future in futures)

    storage = make()
    asyncio.run(main())
    with SQLiteStorageBackend(path) as sync:
        assert len(sync.get_events(run.id)) == 300
    path.unlink()


def test_close_wakes_blocked_submitters(make, run) -> None:
    storage = make(capacity=1)
    errors: Future[Exception] = Future()

    def submit() -> None:
        try:
            storage.submit_event(new_event(run, 2))
        except StorageError as exc:
            errors.set_result(exc)

    with busy(storage):
        storage.submit_event(new_event(run, 1))
        thread = threading.Thread(target=submit)
        thread.start()
        wait_until(lambda: storage._worker._changed._waiters)
        storage._worker.request_close()
        assert type(errors.result(WAIT)) is StorageClosedError
    thread.join(WAIT)


def test_expired_close_fails_waiting_operations(make, run) -> None:
    async def main() -> None:
        with busy(storage):
            futures = [storage.submit_event(new_event(run, n)) for n in range(1, 4)]
            read = asyncio.create_task(storage.get_run(run.id))
            await asyncio.sleep(0)
            patient = asyncio.create_task(storage.close())
            with pytest.raises(StorageError, match="3 writes were not stored.* 0 running"):
                await storage.close(timeout=0.02)
            for future in futures:
                assert type(future.exception(0)) is StorageClosedError
            with pytest.raises(StorageClosedError):
                await read
            assert (storage.stats.pending, storage.stats.failed) == (0, 3)
            await storage.close(timeout=0)
        with pytest.raises(StorageError, match="timed out"):
            await patient
        await storage.close()

    storage = make()
    asyncio.run(main())


def test_expired_close_ends_repetition(make, run, other) -> None:
    async def main() -> None:
        other.execute("BEGIN IMMEDIATE")
        running = storage.submit_event(new_event(run, 1))
        await asyncio.to_thread(wait_until, lambda: storage._worker._running)
        waiting = storage.submit_event(new_event(run, 2))
        with pytest.raises(StorageError, match="1 writes were not stored.* 1 running"):
            await storage.close(timeout=0.05)
        assert type(waiting.exception(0)) is StorageClosedError
        assert type(running.exception(WAIT)) is TransientStorageError
        await storage.close()

    storage = make(busy_timeout=0, retry=RetryPolicy(3, 1000, 1, 1000))
    asyncio.run(storage.open())
    asyncio.run(main())


def test_closing_in_time_or_without_loss_succeeds(make, run) -> None:
    storage = make()
    storage.submit_event(new_event(run, 1))
    asyncio.run(storage.close(timeout=WAIT))
    assert storage.stats.written == 1
    reading = make()
    with busy(reading):
        asyncio.run(reading.close(timeout=0.01))
    with pytest.raises(ValueError, match="timeout"):
        asyncio.run(reading.close(timeout=-1))


def test_closing_without_use_creates_no_file(path) -> None:
    storage = AsyncSQLiteStorageBackend(path)
    asyncio.run(storage.close())
    asyncio.run(storage.close(timeout=0))
    assert not path.exists()
    assert storage._worker._thread is None


# Failure of the thread


def test_broken_thread_fails_everything(make, run, monkeypatch, caplog) -> None:
    def fail(self, writes):
        raise SystemExit

    storage = make(capacity=2)
    blocked: Future[Exception] = Future()

    def submit() -> None:
        try:
            storage.submit_event(new_event(run, 3))
        except StorageError as exc:
            blocked.set_result(exc)

    async def main() -> None:
        with busy(storage) as release:
            monkeypatch.setattr(SQLiteStorageBackend, "_write_group", fail)
            write = storage.submit_event(new_event(run, 1))
            read = asyncio.create_task(storage.get_run(run.id))
            await asyncio.sleep(0)
            later = storage.submit_event(new_event(run, 2))
            flush = asyncio.create_task(storage.flush())
            await asyncio.sleep(0)
            thread = threading.Thread(target=submit)
            thread.start()
            await asyncio.to_thread(wait_until, lambda: storage._worker._changed._waiters)
            release.set()
            for task in (read, flush):
                with pytest.raises(StorageError, match="thread failed: SystemExit"):
                    await task
        for future in (write, later):
            assert type(future.exception(WAIT)) is StorageError
        assert type(blocked.result(WAIT)) is StorageError
        thread.join(WAIT)
        with pytest.raises(StorageError, match="thread failed"):
            await storage.save_run(run)
        with pytest.raises(StorageError, match="thread failed"):
            await storage.flush()
        assert (storage.stats.pending, storage.stats.failed) == (0, 2)
        await storage.close()

    asyncio.run(main())
    assert any(record.levelno == logging.ERROR for record in caplog.records)


# Programs that do not close the storage


def test_collected_backend_completes_its_writes(run, path) -> None:
    storage = AsyncSQLiteStorageBackend(path)
    with busy(storage):
        future = storage.submit_event(new_event(run, 1))
        worker = storage._worker
        del storage
        gc.collect()
        assert worker._abandoned
    future.result(WAIT)
    worker.finished.result(WAIT)
    path.unlink()


def test_idle_thread_sleeps(make, run, monkeypatch) -> None:
    storage = make()
    calls = []
    original = storage._worker._next_group
    asyncio.run(storage.open())
    monkeypatch.setattr(storage._worker, "_next_group", lambda: calls.append(1) or original())
    asyncio.run(storage.open())
    wait_until(lambda: calls)
    seen = len(calls)
    cpu = time.process_time()
    time.sleep(0.2)
    assert len(calls) == seen
    assert time.process_time() - cpu < 0.15


def run_script(path: Path, code: str) -> subprocess.CompletedProcess:
    setup = """
        import asyncio, sqlite3, sys
        from datetime import datetime, timezone
        from agentguard.core import AgentRun, TraceEvent
        from agentguard.storage import AsyncSQLiteStorageBackend, RetryPolicy, _worker

        path = sys.argv[1]
        run = AgentRun(agent_name="script")

        def new_event(n):
            now = datetime.now(timezone.utc)
            return TraceEvent(run_id=run.id, sequence=n, event_type="custom", timestamp=now)
    """
    environment = os.environ | {"PYTHONPATH": str(Path(agentguard.__file__).parents[1])}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(setup) + textwrap.dedent(code), str(path)],
        capture_output=True,
        text=True,
        timeout=50,
        env=environment,
    )


def test_writes_are_completed_at_exit(path) -> None:
    result = run_script(
        path,
        """
        storage = AsyncSQLiteStorageBackend(path)
        storage.submit_run(run)
        for n in range(500):
            storage.submit_event(new_event(n))
        """,
    )
    assert (result.returncode, result.stderr) == (0, "")
    with SQLiteStorageBackend(path) as sync:
        (run_id,) = sync.list_run_ids()
        assert len(sync.get_events(run_id)) == 500


def test_exit_is_not_delayed_without_limit(path) -> None:
    result = run_script(
        path,
        """
        _worker._EXIT_TIMEOUT = 0.3
        retry = RetryPolicy(9, 1000, 1, 1000)
        storage = AsyncSQLiteStorageBackend(path, busy_timeout=0, retry=retry)
        asyncio.run(storage.save_run(run))
        other = sqlite3.connect(path, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        for n in range(5):
            storage.submit_event(new_event(n))
        """,
    )
    assert result.returncode == 0
    assert "5 writes were lost at exit" in result.stderr


# Other processes


def test_use_in_another_process_is_refused(make, run, monkeypatch) -> None:
    storage = make()
    asyncio.run(storage.open())
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: -1)
        for use in (
            lambda: storage.submit_event(new_event(run)),
            lambda: storage.stats,
            lambda: asyncio.run(storage.get_run(run.id)),
            lambda: asyncio.run(storage.flush()),
            lambda: asyncio.run(storage.close()),
        ):
            with pytest.raises(StorageError, match="another process"):
                use()
    asyncio.run(storage.get_run(run.id))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_forked_child_gets_an_error(make, run) -> None:
    storage = make()
    asyncio.run(storage.open())
    child = os.fork()
    if child == 0:
        try:
            storage.submit_event(new_event(run))
        except StorageError:
            os._exit(0)
        os._exit(1)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    asyncio.run(storage.save_event(new_event(run)))


def test_cancelled_future_raises_for_its_owner(make, run) -> None:
    storage = make()
    with busy(storage):
        future = storage.submit_event(new_event(run))
        future.cancel()
    with pytest.raises(CancelledError):
        future.result(WAIT)
    assert sequences(storage, run) == []


def test_submitted_runs_are_limited_too(make, run) -> None:
    storage = make(capacity=1)
    done = threading.Event()

    def submit() -> None:
        storage.submit_run(run)
        done.set()

    with busy(storage):
        storage.submit_run(run)
        thread = threading.Thread(target=submit)
        thread.start()
        assert not done.wait(0.05)
    assert done.wait(WAIT)
    thread.join(WAIT)
