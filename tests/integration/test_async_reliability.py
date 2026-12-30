"""Crashes, contention, cancellation, and recovery of asynchronous persistence."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import Future
from contextlib import aclosing, closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy.engine import Engine

import agentguard
from agentguard.core import AgentRun, TraceEvent
from agentguard.core.enums import RunStatus
from agentguard.core.lifecycle import start_run
from agentguard.integrations import ObservationError
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    RunQuery,
    SQLiteStorageBackend,
    StorageClosedError,
    StorageError,
    TransientStorageError,
)
from agentguard.storage._worker import Job
from agentguard.tracing import AsyncTracingService, TraceRecorder

pytest.importorskip("langgraph")

from langchain_core.runnables import RunnableGenerator, RunnableLambda
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

WAIT = 20
FINAL = {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}


def new_event(run_id: UUID, sequence: int = 0, **values) -> TraceEvent:
    return TraceEvent(
        run_id=run_id,
        sequence=sequence,
        event_type="custom",
        timestamp=datetime.now(timezone.utc),
        **values,
    )


def new_run() -> AgentRun:
    return start_run(AgentRun(agent_name="test"))


def check_file(path) -> None:
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def stored_sequences(path, run_id: UUID) -> list[int]:
    with SQLiteStorageBackend(path) as storage:
        return [event.sequence for event in storage.get_events(run_id)]


def in_thread(function):
    """Return the result of ``function``, or fail instead of waiting forever."""
    future: Future = Future()

    def call() -> None:
        try:
            future.set_result(function())
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=call, daemon=True).start()
    return future.result(WAIT)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


@pytest.fixture
def lock(path):
    """Lock the database until the returned function is called."""
    others = []

    def begin():
        other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        others.append(other)
        other.execute("BEGIN EXCLUSIVE")
        return lambda: other.execute("ROLLBACK")

    yield begin
    for other in others:
        other.close()


@pytest.fixture
def service(path):
    storage = AsyncSQLiteStorageBackend(path, busy_timeout=0.2)
    yield AsyncTracingService(storage, TraceRecorder())
    storage._worker.request_close()
    storage._worker.finished.result(WAIT)


def observe(service, function, **config):
    adapter = LangChainAdapter(service)
    adapter.start(config=config)
    return adapter.observe(RunnableLambda(function), run_id=uuid4())


# Processes

PRELUDE = """
import asyncio, os, sys, threading, time
from datetime import datetime, timezone
from uuid import UUID
from agentguard.core import AgentRun, TraceEvent
from agentguard.core.lifecycle import start_run
from agentguard.storage import *
from agentguard.storage._worker import Job

path, run_id = sys.argv[1], UUID(sys.argv[2])
run = start_run(AgentRun(id=run_id, agent_name="test"))

def new_event(sequence, **values):
    now = datetime.now(timezone.utc)
    return TraceEvent(
        run_id=run_id, sequence=sequence, event_type="custom", timestamp=now, **values)
"""


@pytest.fixture
def spawn(path, tmp_path):
    processes = []

    def start(code: str, run_id: UUID, *args: str) -> subprocess.Popen:
        source = str(Path(agentguard.__file__).parents[1])
        process = subprocess.Popen(
            [sys.executable, "-c", PRELUDE + textwrap.dedent(code), str(path), str(run_id), *args],
            env={**os.environ, "PYTHONPATH": source},
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processes.append(process)
        return process

    yield start
    for process in processes:
        process.kill()
        process.communicate()


@pytest.mark.parametrize("moment", ["INSERT INTO events", "COMMIT"])
def test_killed_process_loses_only_what_was_not_acknowledged(path, spawn, moment) -> None:
    process = spawn(
        """
        from sqlalchemy import event

        async def main():
            storage = AsyncSQLiteStorageBackend(path)
            await storage.save_run(run)
            await storage.save_events(new_event(i) for i in range(1, 51))
            await storage.save_event(new_event(51))

            def install(sync):
                # Many pages, so that some of them are written before the commit.
                with sync._engine.connect() as connection:
                    connection.exec_driver_sql("PRAGMA cache_size = 5")
                if sys.argv[3] == "COMMIT":
                    event.listen(sync._engine, "commit", lambda _: os._exit(9))
                else:
                    @event.listens_for(sync._engine, "after_cursor_execute")
                    def executed(connection, cursor, statement, *_):
                        if statement.startswith(sys.argv[3]):
                            os._exit(9)

            storage._worker.submit(Job(action=install))
            await storage.save_events(
                new_event(i, payload={"text": "x" * 2000}) for i in range(52, 352))

        asyncio.run(main())
        """,
        run_id := uuid4(),
        moment,
    )
    _, stderr = process.communicate(timeout=WAIT)
    assert process.returncode == 9, stderr
    assert stored_sequences(path, run_id) == list(range(1, 52))
    check_file(path)

    # The next process finds the run as it was, and can end it.
    async def resume():
        async with AsyncSQLiteStorageBackend(path) as storage:
            assert (await storage.get_run(run_id)).status is RunStatus.RUNNING
            service = AsyncTracingService(storage, TraceRecorder())
            await service.fail_run(await service.get_run(run_id))
            assert (await storage.get_run(run_id)).status is RunStatus.FAILED

    asyncio.run(resume())


def test_process_killed_from_outside_keeps_acknowledged_batches(path, spawn) -> None:
    process = spawn(
        """
        async def main():
            async with AsyncSQLiteStorageBackend(path) as storage:
                await storage.save_run(run)
                for start in range(1, 10**6, 20):
                    await storage.save_events(new_event(i) for i in range(start, start + 20))
                    print(start + 19, flush=True)

        asyncio.run(main())
        """,
        run_id := uuid4(),
    )
    watchdog = threading.Timer(WAIT, process.kill)
    watchdog.start()
    for _ in range(10):
        process.stdout.readline()
    process.kill()
    watchdog.cancel()
    rest = process.communicate(timeout=WAIT)[0].split()
    acknowledged = int(rest[-1]) if rest else 200
    stored = stored_sequences(path, run_id)
    assert stored == list(range(1, len(stored) + 1))
    assert len(stored) >= acknowledged >= 200
    assert len(stored) % 20 == 0
    check_file(path)


@pytest.mark.parametrize("end", ["raise RuntimeError('end')", "sys.exit(3)"])
def test_exit_without_close_completes_submitted_writes(path, spawn, end) -> None:
    process = spawn(
        f"""
        import sqlite3

        async def main():
            storage = AsyncSQLiteStorageBackend(path, busy_timeout=0.05)
            await storage.save_run(run)
            other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            other.execute("BEGIN EXCLUSIVE")
            threading.Timer(0.4, other.execute, ["ROLLBACK"]).start()
            for i in range(1, 301):
                storage.submit_event(new_event(i))
            {end}

        asyncio.run(main())
        """,
        run_id := uuid4(),
    )
    _, stderr = process.communicate(timeout=WAIT)
    assert process.returncode == (3 if "exit" in end else 1), stderr
    assert "lost" not in stderr
    assert stored_sequences(path, run_id) == list(range(1, 301))


def test_two_processes_write_one_new_file(path, spawn, tmp_path) -> None:
    code = """
        async def main():
            retry = RetryPolicy(max_attempts=50, initial_delay=0.005, max_delay=0.05)
            storage = AsyncSQLiteStorageBackend(path, batch_size=5, busy_timeout=0.01, retry=retry)
            print("ready", flush=True)
            while not os.path.exists(sys.argv[3]):
                time.sleep(0.001)
            await storage.save_run(run)
            await asyncio.gather(*(storage.save_event(new_event(i)) for i in range(1, 301)))
            stats = storage.stats
            await storage.close()
            assert (stats.written, stats.failed, stats.pending) == (301, 0, 0), stats

        asyncio.run(main())
        """
    go = tmp_path / "go"
    runs = [uuid4(), uuid4()]
    processes = [spawn(code, run_id, str(go)) for run_id in runs]
    for process in processes:
        assert process.stdout.readline() == "ready\n"
    go.touch()
    for process in processes:
        _, stderr = process.communicate(timeout=WAIT)
        assert process.returncode == 0, stderr
    for run_id in runs:
        assert stored_sequences(path, run_id) == list(range(1, 301))
    check_file(path)


# Database files


def test_two_connections_can_create_the_schema_at_once(path) -> None:
    others = []

    def create_first(connection, cursor, statement, *_) -> None:
        if "CREATE TABLE" in statement and not others:
            others.append(1)
            SQLiteStorageBackend(path).close()

    sqlalchemy_event.listen(Engine, "before_cursor_execute", create_first)
    try:
        SQLiteStorageBackend(path).close()
    finally:
        sqlalchemy_event.remove(Engine, "before_cursor_execute", create_first)
    assert others


def test_full_disk_fails_whole_writes_and_is_survived(path) -> None:
    async def pragma(storage, text):
        def action(sync):
            with sync._engine.connect() as connection:
                return connection.exec_driver_sql(f"PRAGMA {text}").scalar()

        return await asyncio.wrap_future(storage._worker.submit(Job(action=action)))

    async def main():
        run = new_run()
        async with AsyncSQLiteStorageBackend(path) as storage:
            await storage.save_run(run)
            await storage.save_event(new_event(run.id, 1))
            pages = await pragma(storage, "page_count")
            await pragma(storage, f"max_page_count = {pages + 3}")
            events = [new_event(run.id, i, payload={"text": "x" * 3000}) for i in range(2, 40)]
            results = await asyncio.gather(
                storage.save_events(events[:20]),
                *(asyncio.wrap_future(storage.submit_event(event)) for event in events[20:]),
                return_exceptions=True,
            )
            assert isinstance(results[0], StorageError)
            assert not any(isinstance(each, TransientStorageError) for each in results)
            accepted = [e.sequence for e, r in zip(events[20:], results[1:]) if r is None]
            assert len(accepted) < len(events[20:])
            stored = [event.sequence for event in await storage.get_events(run.id)]
            assert stored == [1, *accepted]
            stats = storage.stats
            assert (stats.pending, stats.written) == (0, 2 + len(accepted))
            assert stats.failed == len(events) - len(accepted)

            await pragma(storage, "max_page_count = 100000")
            await storage.save_events(e for e in events if e.sequence not in stored)
        assert stored_sequences(path, run.id) == list(range(1, 40))

    asyncio.run(main())
    check_file(path)


def test_read_only_file_without_indexes_can_be_read(path) -> None:
    run = new_run()
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(run)
    with closing(sqlite3.connect(path)) as connection:
        names = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL"
        ).fetchall()
        assert names
        for (name,) in names:
            connection.execute(f"DROP INDEX {name}")
        connection.commit()

    async def main():
        async with AsyncSQLiteStorageBackend(path) as storage:
            assert await storage.get_run(run.id) == run
            assert (await storage.query_runs(RunQuery())).total == 1
            with pytest.raises(StorageError):
                await storage.save_event(new_event(run.id, 1))

    os.chmod(path, stat.S_IREAD)
    try:
        asyncio.run(main())
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    # An old file which is writable gets its indexes, and keeps its data.
    SQLiteStorageBackend(path).close()
    with closing(sqlite3.connect(path)) as connection:
        assert set(names) <= set(connection.execute("SELECT name FROM sqlite_master"))


def test_damaged_file_fails_and_works_after_it_was_restored(path) -> None:
    run = new_run()
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(run)
    good = path.read_bytes()
    path.write_bytes(b"garbage" * 2000)

    async def main():
        storage = AsyncSQLiteStorageBackend(path)
        for _ in range(2):
            with pytest.raises(StorageError):
                await storage.save_event(new_event(run.id, 1))
        path.write_bytes(good)
        await storage.save_event(new_event(run.id, 1))
        assert (storage.stats.written, storage.stats.failed) == (1, 2)
        await storage.close()

    asyncio.run(main())
    assert stored_sequences(path, run.id) == [1]


# Cancellation


def test_cancellation_storm_keeps_counters_consistent(path) -> None:
    async def main():
        run = new_run()
        async with AsyncSQLiteStorageBackend(path, capacity=20, batch_size=7) as storage:
            await storage.save_run(run)
            tasks = [
                asyncio.create_task(storage.save_event(new_event(run.id, i))) for i in range(1, 501)
            ]
            for index, task in enumerate(tasks):
                if index % 25 == 0:
                    await asyncio.sleep(0.001)
                if index % 3:
                    task.cancel()
                    task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            await storage.flush()
            stored = {event.sequence for event in await storage.get_events(run.id)}
            acknowledged = {i for i, each in enumerate(results, 1) if each is None}
            assert acknowledged <= stored
            assert len(acknowledged) >= 500 // 3
            stats = storage.stats
            assert (stats.pending, stats.failed) == (0, 0)
            assert stats.written == 1 + len(stored)
            assert not storage._worker._jobs

    asyncio.run(main())


class State(TypedDict):
    x: int


def start_execution(service, kind):
    """Return the ID and the coroutine of an execution with some awaits."""

    async def step(value):
        await asyncio.sleep(0)
        return {"x": 1}

    async def steps(values):
        async for _ in values:
            for index in range(3):
                await asyncio.sleep(0)
                yield index

    run_id = uuid4()
    if kind == "langgraph":
        builder = StateGraph(State)
        builder.add_node("node", step)
        builder.add_edge(START, "node")
        builder.add_edge("node", END)
        adapter = LangGraphAdapter(service)
        adapter.start()
        return run_id, adapter.observe(builder.compile(), run_id=run_id).aconsume({"x": 0})
    adapter = LangChainAdapter(service)
    adapter.start()
    if kind == "ainvoke":
        return run_id, adapter.observe(RunnableLambda(step), run_id=run_id).ainvoke({"x": 0})
    handle = adapter.observe(RunnableGenerator(steps), run_id=run_id)

    async def consume():
        async with aclosing(handle.astream({"x": 0})) as stream:
            async for _ in stream:
                pass

    return run_id, consume()


@pytest.mark.parametrize("kind", ["ainvoke", "astream", "langgraph"])
def test_cancellation_at_any_await_leaves_no_run_unfinished(path, kind) -> None:
    async def main():
        async with AsyncSQLiteStorageBackend(path) as storage:
            service = AsyncTracingService(storage, TraceRecorder())
            seen = set()
            for ticks in range(0, 28, 2):
                run_id, execution = start_execution(service, kind)
                task = asyncio.create_task(execution)
                for _ in range(ticks):
                    # Some awaits need the storage, others only the event loop.
                    await asyncio.sleep(0.001 if ticks < 8 else 0)
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                await asyncio.wait([task], timeout=WAIT)
                assert task.done()
                if run_id not in await storage.list_run_ids():
                    assert task.cancelled()
                    continue
                run = await storage.get_run(run_id)
                assert run.status in FINAL
                assert run.status is RunStatus.COMPLETED or task.cancelled()
                sequences = [event.sequence for event in await storage.get_events(run_id)]
                assert sequences == list(range(1, len(sequences) + 1))
                seen.add(run.status)
            assert RunStatus.CANCELLED in seen
            assert service._writes == {}
            assert service._barriers == []

    asyncio.run(main())


def test_failure_of_a_task_group_ends_its_runs(service) -> None:
    async def forever(value):
        await asyncio.sleep(WAIT)

    async def main():
        started = [observe(service, forever) for _ in range(5)]

        async def fail():
            while not all(handle.active for handle in started):
                await asyncio.sleep(0.001)
            raise ZeroDivisionError

        with pytest.raises(ExceptionGroup):
            async with asyncio.TaskGroup() as group:
                for handle in started:
                    group.create_task(handle.ainvoke(1))
                group.create_task(fail())
        for handle in started:
            run = await service.get_run(handle.recorded_run.id)
            assert run.status is RunStatus.CANCELLED
            assert run == handle.recorded_run

    asyncio.run(main())


def test_storage_failure_does_not_replace_a_cancellation(service) -> None:
    async def main():
        handle = observe(service, lambda value: value)
        storage = service._storage
        submit, failing, submitted = storage.submit_event, Future(), asyncio.Event()

        def selective(event):
            if event.event_type != "run_completed":
                return submit(event)
            submitted.set()
            return failing

        storage.submit_event = selective
        task = asyncio.create_task(handle.ainvoke(1))
        await submitted.wait()
        await asyncio.sleep(0.01)
        task.cancel()
        threading.Timer(0.05, failing.set_exception, [StorageError("lost")]).start()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert isinstance(caught.value.__cause__, ObservationError)
        assert len(handle.failures) == 1

    asyncio.run(main())


def test_second_cancellation_does_not_wait_for_writes_of_the_blocked_loop(service, lock) -> None:
    async def main():
        unlocks, entered = [], asyncio.Event()

        async def step(value):
            unlocks.append(lock())
            entered.set()
            # Continues as a task of this loop when the step is cancelled.
            await service.record_event(new_event(handle.recorded_run.id))

        handle = observe(service, step)
        task = asyncio.create_task(handle.ainvoke(1))
        await entered.wait()
        await asyncio.sleep(0.02)
        threading.Timer(0.3, unlocks[0]).start()
        task.cancel()
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await service.settle() == []
        assert (await service.get_run(handle.recorded_run.id)).status is RunStatus.CANCELLED
        events = await service.get_events(handle.recorded_run.id)
        assert [e.sequence for e in events] == list(range(1, len(events) + 1))

    in_thread(lambda: asyncio.run(main()))


def test_closing_in_the_loop_does_not_wait_for_a_thread_that_needs_the_loop(service, lock) -> None:
    entered, leave = threading.Event(), threading.Event()

    def step(value):
        entered.set()
        leave.wait(WAIT)

    async def main():
        handle = observe(service, step)
        execution = asyncio.create_task(asyncio.to_thread(handle.invoke, 1))
        await asyncio.to_thread(entered.wait, WAIT)
        unlock = lock()
        record = asyncio.create_task(service.record_event(new_event(handle.recorded_run.id)))
        await asyncio.sleep(0.02)
        record.cancel()
        await asyncio.wait([record])
        leave.set()
        while handle.active:
            await asyncio.sleep(0.001)
        threading.Timer(0.1, unlock).start()
        handle.close()
        assert handle.recorded_run.status is RunStatus.COMPLETED
        await execution
        assert await service.settle() == []

    in_thread(lambda: asyncio.run(main()))


def test_write_of_a_closed_event_loop_is_reported(service, lock) -> None:
    run = new_run()
    asyncio.run(service.start_run(run))
    unlock = lock()
    loop = asyncio.new_event_loop()
    task = loop.create_task(service.record_event(new_event(run.id)))
    loop.run_until_complete(asyncio.sleep(0.02))
    task.cancel()
    loop.run_until_complete(asyncio.wait([task]))
    loop.close()
    unlock()
    (failure,) = in_thread(lambda: asyncio.run(service.settle()))
    assert isinstance(failure, StorageError)
    assert service._writes == {}


# Interruption, closing, and callbacks


@pytest.mark.parametrize(
    ("wait", "status"), [(1, RunStatus.FAILED), (3, RunStatus.COMPLETED), (4, RunStatus.COMPLETED)]
)
def test_keyboard_interrupt_while_waiting_leaves_a_final_state(service, wait, status) -> None:
    waits, settle = [], service.settle_blocking

    def interrupted(run_id=None):
        waits.append(1)
        if len(waits) == wait:
            raise KeyboardInterrupt
        return settle(run_id)

    service.settle_blocking = interrupted
    handle = observe(service, lambda value: value)
    with pytest.raises(KeyboardInterrupt) as caught:
        handle.invoke(1)
    # Not only after the traceback was released.
    assert caught.tb is not None
    asyncio.run(service.settle())
    assert asyncio.run(service.get_run(handle.recorded_run.id)).status is status
    assert handle.recorded_run.status is status
    handle.close()


def test_storage_closed_during_runs_reports_and_allows_recovery(path) -> None:
    recorder = TraceRecorder()

    async def main():
        storage = AsyncSQLiteStorageBackend(path)
        service = AsyncTracingService(storage, recorder)
        entered = []
        gate = asyncio.Event()

        async def step(value):
            entered.append(value)
            await gate.wait()
            return value

        handles = [observe(service, step) for _ in range(5)]
        tasks = [asyncio.create_task(handle.ainvoke(1)) for handle in handles]
        while len(entered) < 5:
            await asyncio.sleep(0.001)
        await storage.close()
        gate.set()
        for handle, result in zip(handles, await asyncio.gather(*tasks, return_exceptions=True)):
            assert isinstance(result, ObservationError)
            assert result.result == 1
            assert {type(each) for each in handle.failures} == {StorageClosedError}
            assert handle.recorded_run.status is RunStatus.COMPLETED

        async with AsyncSQLiteStorageBackend(path) as storage:
            service = AsyncTracingService(storage, recorder)
            for handle in handles:
                assert (await service.get_run(handle.recorded_run.id)).status is RunStatus.RUNNING
                assert (await service.recover_run(handle.recorded_run)).recovered > 0
                assert await service.get_run(handle.recorded_run.id) == handle.recorded_run
                events = await service.get_events(handle.recorded_run.id)
                assert events == recorder.get_events(handle.recorded_run.id)

    asyncio.run(main())


def test_stream_collected_in_the_storage_thread_does_not_block_it(service) -> None:
    handle = observe(service, lambda value: value)
    streams = [handle.stream(1)]
    next(streams[0])
    # Garbage collection can end an abandoned iterator in any thread.
    job = Job(action=lambda storage: streams.clear())
    service._storage._worker.submit(job).result(WAIT)
    asyncio.run(service._storage.flush())
    assert asyncio.run(service.get_run(handle.recorded_run.id)).status is RunStatus.CANCELLED


def test_observation_can_be_closed_while_its_task_ends_it(service, lock) -> None:
    async def main():
        unlocks = []

        async def step(value):
            unlocks.append(lock())

        handle = observe(service, step)
        task = asyncio.create_task(handle.ainvoke(1))
        while not unlocks or handle.active:
            await asyncio.sleep(0.001)
        handle.close()  # Must not wait for the task, which needs this thread.
        waiting = asyncio.create_task(handle.aclose())
        await asyncio.sleep(0.02)
        assert not waiting.done()
        unlocks[0]()
        await task
        await waiting
        assert (await service.get_run(handle.recorded_run.id)).status is RunStatus.COMPLETED

    in_thread(lambda: asyncio.run(main()))


def test_callbacks_on_a_full_queue_do_not_stop_the_loop_forever(path, lock) -> None:
    async def main():
        async with AsyncSQLiteStorageBackend(path, capacity=5, busy_timeout=0.2) as storage:
            service = AsyncTracingService(storage, TraceRecorder())

            async def step(value):
                threading.Timer(0.2, lock()).start()
                for _ in range(50):
                    service.submit_event(new_event(handle.recorded_run.id))

            handle = observe(service, step)
            await handle.ainvoke(1)
            events = await service.get_events(handle.recorded_run.id)
            assert [e.sequence for e in events] == list(range(1, len(events) + 1))
            assert len(events) >= 52

    in_thread(lambda: asyncio.run(main()))


# Recovery


def test_concurrent_recoveries_and_records_do_not_fail(service) -> None:
    async def main():
        run = new_run()
        await service.start_run(run)
        for _ in range(5):
            for _ in range(5):
                service._recorder.record(new_event(run.id))
            results = await asyncio.gather(
                *(service.recover_run(run) for _ in range(3)),
                *(service.record_event(new_event(run.id)) for _ in range(3)),
            )
            assert sum(each.recovered for each in results[:3]) >= 5
            assert all(each.conflicts == () for each in results[:3])
        assert await service.get_events(run.id) == service._recorder.get_events(run.id)

    asyncio.run(main())


def test_recovery_does_not_hide_a_later_failure(service) -> None:
    async def main():
        run = new_run()
        service._recorder.record(new_event(run.id))
        storage = service._storage
        save = storage.save_events

        async def save_events(events):
            failed: Future = Future()
            storage.submit_event = lambda event: failed
            service.submit_event(new_event(run.id))
            failed.set_exception(StorageError("later"))
            await save(events)

        storage.save_events = save_events
        assert (await service.recover_run(run)).recovered == 1
        assert [str(error) for error in await service.settle()] == ["later"]

    asyncio.run(main())


def test_failed_recovery_keeps_the_failures(service, lock) -> None:
    async def main():
        run = new_run()
        failed: Future = Future()
        service._storage.submit_event = lambda event: failed
        service.submit_event(new_event(run.id))
        failed.set_exception(StorageError("first"))

        async def save_run(run):
            raise StorageError("second")

        service._storage.save_run = save_run
        with pytest.raises(StorageError, match="second"):
            await service.recover_run(run)
        assert [str(error) for error in await service.settle()] == ["first"]

    asyncio.run(main())


def test_nothing_is_kept_for_finished_runs(service) -> None:
    async def main():
        for _ in range(15):
            await observe(service, lambda value: value).ainvoke(1)
        assert service._writes == {}
        assert service._barriers == []
        assert not service._storage._worker._jobs

    asyncio.run(main())
