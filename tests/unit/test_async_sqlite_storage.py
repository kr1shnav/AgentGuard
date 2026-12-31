import asyncio
import inspect
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, RunStatus, TraceEvent
from agentguard.storage import (
    AsyncQueryableStorage,
    AsyncSQLiteStorageBackend,
    AsyncStorageBackend,
    RetryPolicy,
    RunQuery,
    SQLiteStorageBackend,
    StorageClosedError,
    StorageError,
    StorageNotFoundError,
    TransientStorageError,
    WriteBehindStorage,
    create_async_storage_backend,
)


def new_event(run: AgentRun, sequence: int = 1, **values) -> TraceEvent:
    return TraceEvent(
        run_id=run.id,
        sequence=sequence,
        event_type="custom",
        timestamp=datetime.now(timezone.utc),
        **values,
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


def test_backend_implements_the_protocols() -> None:
    storage = AsyncSQLiteStorageBackend()
    for protocol in (AsyncStorageBackend, AsyncQueryableStorage, WriteBehindStorage):
        assert isinstance(storage, protocol)


def test_operations(path) -> None:
    async def main() -> None:
        run, other = AgentRun(agent_name="Grüße 🎉"), AgentRun(agent_name="b")
        events = [new_event(run, n, payload={"text": "日本語 🎉", "n": n}) for n in range(1, 8)]
        async with AsyncSQLiteStorageBackend(path) as storage:
            await storage.save_run(run)
            await storage.save_run(other)
            await storage.save_event(events[0])
            await storage.save_events(iter(events[1:]))
            await storage.save_events([])
            assert await storage.get_run(run.id) == run
            assert await storage.get_events(run.id) == tuple(events)
            assert (await storage.get_trace(run.id)).events == events
            assert set(await storage.list_run_ids()) == {run.id, other.id}

            finished = run.model_copy(update={"status": RunStatus.COMPLETED})
            await storage.save_run(finished)
            page = await storage.query_runs(RunQuery(statuses=(RunStatus.COMPLETED,)))
            assert page.runs == (finished,)

            await storage.delete_run(run.id)
            for operation in (
                storage.get_run(run.id),
                storage.get_events(run.id),
                storage.get_trace(run.id),
                storage.delete_run(run.id),
                storage.save_event(events[0]),
            ):
                with pytest.raises(StorageNotFoundError):
                    await operation
            await storage.clear()
            assert await storage.list_run_ids() == ()

    asyncio.run(main())


def test_events_are_read_in_batches(path) -> None:
    async def main() -> None:
        run = AgentRun(agent_name="a")
        events = [new_event(run, n) for n in range(1, 8)]
        async with AsyncSQLiteStorageBackend(path) as storage:
            await storage.save_run(run)
            await storage.save_events(events)
            for size in (1, 3, 7, 100):
                found = [e async for e in storage.iter_events(run.id, batch_size=size)]
                assert found == events
            found = [e async for e in storage.iter_events(run.id, after_sequence=5)]
            assert found == events[5:]
            assert [e async for e in storage.iter_events(run.id, after_sequence=7)] == []

            unknown = storage.iter_events(uuid4())
            with pytest.raises(StorageNotFoundError):
                await anext(unknown)
            with pytest.raises(ValueError, match="batch_size"):
                storage.iter_events(run.id, batch_size=0)

            partly = storage.iter_events(run.id, batch_size=2)
            assert [await anext(partly), await anext(partly)] == events[:2]
            await storage.delete_run(run.id)
            with pytest.raises(StorageNotFoundError):
                await anext(partly)

    asyncio.run(main())


def test_files_are_shared_with_the_synchronous_backend(path) -> None:
    first, second = AgentRun(agent_name="a"), AgentRun(agent_name="b")

    async def main() -> None:
        async with AsyncSQLiteStorageBackend(path) as storage:
            with SQLiteStorageBackend(path) as sync:
                sync.save_run(first)
                assert await storage.get_run(first.id) == first
                await storage.save_run(second)
                await storage.save_event(new_event(second))
                assert sync.get_run(second.id) == second

    asyncio.run(main())
    with SQLiteStorageBackend(path) as sync:
        assert len(sync.get_events(second.id)) == 1


@pytest.mark.parametrize("database", [":memory:", "sqlite://", "sqlite:///:memory:"])
def test_databases_in_memory_are_kept_until_closing(database) -> None:
    async def main() -> None:
        run = AgentRun(agent_name="a")
        async with create_async_storage_backend(StorageConfig(database)) as storage:
            await storage.save_run(run)
            await asyncio.gather(*(storage.save_event(new_event(run, n)) for n in range(1, 50)))
            assert len(await storage.get_events(run.id)) == 49

    asyncio.run(main())


@pytest.mark.parametrize("form", ["{}", "sqlite:///{}"])
def test_factory_accepts_paths_and_urls(tmp_path, form) -> None:
    path = tmp_path / "file.sqlite" if "sqlite:" in form else tmp_path / "new" / "file.sqlite"
    storage = create_async_storage_backend(StorageConfig(form.format(path)), capacity=5)
    asyncio.run(storage.open())
    asyncio.run(storage.close())
    assert path.exists()


def test_relative_paths_are_resolved_at_construction(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    storage = AsyncSQLiteStorageBackend("runs.sqlite")
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")
    asyncio.run(storage.open())
    asyncio.run(storage.close())
    assert (tmp_path / "runs.sqlite").exists()


def test_database_is_opened_with_the_first_operation(path) -> None:
    storage = AsyncSQLiteStorageBackend(path)
    asyncio.run(storage.flush())
    assert not path.exists()
    assert asyncio.run(storage.list_run_ids()) == ()
    assert path.exists()
    asyncio.run(storage.close())


def test_failed_opening_is_tried_again(tmp_path) -> None:
    async def main() -> None:
        path = tmp_path / "missing" / "runs.sqlite"
        storage = AsyncSQLiteStorageBackend(path)
        with pytest.raises(StorageError, match="failed to open the database"):
            await storage.open()
        results = await asyncio.gather(
            *(storage.save_run(AgentRun(agent_name="a")) for _ in range(3)), return_exceptions=True
        )
        assert {str(error) for error in results} == {"failed to open the database"}
        assert len({id(error) for error in results}) == 3
        path.parent.mkdir()
        await storage.save_run(AgentRun(agent_name="a"))
        assert storage.stats.failed == 3
        await storage.close()

    asyncio.run(main())


def test_event_loop_runs_while_the_database_is_locked(path) -> None:
    async def main(other) -> None:
        run = AgentRun(agent_name="a")
        async with AsyncSQLiteStorageBackend(path, busy_timeout=5) as storage:
            other.execute("BEGIN EXCLUSIVE")
            tasks = [asyncio.create_task(storage.save_run(run)) for _ in range(3)]
            tasks.append(asyncio.create_task(storage.get_run(run.id)))
            ticks = 0
            longest = 0.0
            for _ in range(20):
                started = time.perf_counter()
                await asyncio.sleep(0.005)
                longest = max(longest, time.perf_counter() - started)
                ticks += 1
            assert not any(task.done() for task in tasks)
            assert longest < 2
            other.execute("ROLLBACK")
            assert (await asyncio.gather(*tasks))[-1] == run

    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        asyncio.run(main(other))


def test_reads_are_repeated_and_finally_fail(path) -> None:
    async def main(other) -> None:
        retry = RetryPolicy(max_attempts=3, initial_delay=0)
        async with AsyncSQLiteStorageBackend(path, busy_timeout=0, retry=retry) as storage:
            other.execute("BEGIN EXCLUSIVE")
            with pytest.raises(TransientStorageError, match="failed to list stored runs"):
                await storage.list_run_ids()
            assert storage.stats.retries == 2
            other.execute("ROLLBACK")
            assert await storage.list_run_ids() == ()

    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        asyncio.run(main(other))


def test_backend_is_not_bound_to_a_loop_or_thread() -> None:
    storage = AsyncSQLiteStorageBackend()
    run = AgentRun(agent_name="a")
    asyncio.run(storage.save_run(run))

    def save(first: int) -> None:
        async def main() -> None:
            for n in range(first, first + 10):
                await storage.save_event(new_event(run, n))

        asyncio.run(main())

    threads = [threading.Thread(target=save, args=(n * 10 + 1,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert [e.sequence for e in asyncio.run(storage.get_events(run.id))] == list(range(1, 41))
    asyncio.run(storage.close())


def test_closed_backend_refuses_operations(path) -> None:
    async def main() -> None:
        run = AgentRun(agent_name="a")
        async with AsyncSQLiteStorageBackend(path) as storage:
            assert not storage.closed
        assert storage.closed
        for operation in (
            storage.open(),
            storage.save_run(run),
            storage.save_event(new_event(run)),
            storage.save_events([new_event(run)]),
            storage.get_run(run.id),
            storage.list_run_ids(),
            storage.query_runs(RunQuery()),
            anext(storage.iter_events(run.id)),
            storage.delete_run(run.id),
            storage.clear(),
            storage.flush(),
        ):
            with pytest.raises(StorageClosedError):
                await operation
        with pytest.raises(StorageClosedError):
            storage.submit_run(run)
        await storage.close()

    asyncio.run(main())


@pytest.mark.parametrize(
    "options",
    [
        {"capacity": 0},
        {"batch_size": 0},
        {"batch_size": 1.5},
        {"overflow": "drop"},
        {"busy_timeout": -1},
        {"busy_timeout": float("nan")},
    ],
)
def test_invalid_options_are_rejected(options) -> None:
    with pytest.raises(ValueError, match=next(iter(options))):
        AsyncSQLiteStorageBackend(**options)


def test_busy_timeout_of_a_url_can_be_kept(path) -> None:
    async def timeout(**options) -> int:
        async with AsyncSQLiteStorageBackend(f"sqlite:///{path}?timeout=7", **options) as storage:
            return await storage._execute(
                lambda sync: (
                    sync._engine.connect().exec_driver_sql("PRAGMA busy_timeout").scalar_one()
                )
            )

    assert asyncio.run(timeout()) == 1000
    assert asyncio.run(timeout(busy_timeout=None)) == 7000


def test_synchronous_interface_is_stable() -> None:
    """A change here can break other code, so it must be made on purpose."""
    public = {
        name: list(inspect.signature(member).parameters)
        for name, member in vars(SQLiteStorageBackend).items()
        if not name.startswith("_")
    }
    assert public == {
        "save_run": ["self", "run"],
        "save_event": ["self", "event"],
        "save_events": ["self", "events"],
        "get_run": ["self", "run_id"],
        "get_events": ["self", "run_id"],
        "get_trace": ["self", "run_id"],
        "list_run_ids": ["self"],
        "query_runs": ["self", "query"],
        "run_statistics": ["self", "query"],
        "event_position": ["self", "run_id"],
        "iter_events": ["self", "run_id", "after_sequence", "batch_size"],
        "delete_run": ["self", "run_id"],
        "clear": ["self"],
        "close": ["self"],
    }
    assert list(inspect.signature(SQLiteStorageBackend).parameters) == ["database", "busy_timeout"]


def test_retry_must_be_a_policy() -> None:
    with pytest.raises(TypeError, match="RetryPolicy"):
        AsyncSQLiteStorageBackend(retry=None)
