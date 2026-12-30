"""Asynchronous persistence under load: many runs, tasks, threads, and backends."""

import asyncio
import importlib.util
import threading
import tracemalloc
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agentguard.core import AgentRun, RunStatus, TraceEvent
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    RetryPolicy,
    RunQuery,
    SQLiteStorageBackend,
    StorageError,
    StorageQueueFullError,
)
from agentguard.tracing import AsyncTracingService, TraceRecorder

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
SCRIPT = Path(__file__).parents[2] / "scripts" / "benchmark_persistence.py"


@pytest.fixture
def path(tmp_path):
    return tmp_path / "runs.sqlite"


def new_run(name: str = "a") -> AgentRun:
    return AgentRun(agent_name=name, status=RunStatus.RUNNING, started_at=NOW)


def new_event(run: AgentRun, sequence: int = 0, **payload) -> TraceEvent:
    return TraceEvent(
        run_id=run.id, sequence=sequence, event_type="custom", timestamp=NOW, payload=payload
    )


def execute(main) -> None:
    """Run a test which must not wait forever if a write is never completed."""

    async def limited() -> None:
        async with asyncio.timeout(60):
            await main

    asyncio.run(limited())


@asynccontextmanager
async def held(storage: AsyncSQLiteStorageBackend):
    """Keep the storage thread busy until the block ends."""
    release, reached = threading.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def hold(_: SQLiteStorageBackend) -> None:
        loop.call_soon_threadsafe(reached.set)
        release.wait(60)

    task = asyncio.ensure_future(storage._execute(hold))
    await reached.wait()
    try:
        yield
    finally:
        release.set()
        await task


def test_concurrent_runs_with_several_writers_each(path) -> None:
    runs, writers, events = 40, 4, 10

    async def main() -> None:
        recorder = TraceRecorder()

        async def write(run: AgentRun, writer: int) -> None:
            for number in range(events):
                event = new_event(run, agent=run.agent_name, writer=writer, number=number)
                if writer % 2:
                    service.submit_event(event)
                    await asyncio.sleep(0)
                else:
                    await service.record_event(event)

        async def execute_run(number: int) -> AgentRun:
            run = new_run(f"agent-{number}")
            await service.start_run(run)
            await asyncio.gather(*(write(run, writer) for writer in range(writers)))
            await service.flush(run.id)
            return await (service.fail_run if number % 4 == 0 else service.complete_run)(run)

        async with AsyncSQLiteStorageBackend(path) as storage:
            service = AsyncTracingService(storage, recorder)
            finished = await asyncio.gather(*(execute_run(number) for number in range(runs)))
            stats = storage.stats
        assert (stats.pending, stats.failed) == (0, 0)
        assert stats.written == runs * (writers * events + 2)
        assert stats.transactions < stats.written

        with SQLiteStorageBackend(path) as stored:
            assert set(stored.list_run_ids()) == {run.id for run in finished}
            assert stored.query_runs(RunQuery(statuses=(RunStatus.FAILED,))).total == runs / 4
            for run in finished:
                assert stored.get_run(run.id) == run
                found = stored.get_events(run.id)
                assert found == recorder.get_events(run.id)
                assert [event.sequence for event in found] == list(range(1, writers * events + 1))
                assert {event.payload["agent"] for event in found} == {run.agent_name}
                for writer in range(writers):
                    own = [e.payload["number"] for e in found if e.payload["writer"] == writer]
                    assert own == list(range(events))

    execute(main())


def test_reads_beside_writes_are_consistent(path) -> None:
    async def main() -> None:
        acknowledged = 0
        done = False
        run = new_run()

        async def write_events() -> None:
            nonlocal acknowledged, done
            for first in range(1, 301, 5):
                await storage.save_events([new_event(run, first + n) for n in range(5)])
                acknowledged = first + 4
            done = True

        async def write_runs() -> None:
            for number in range(50):
                await storage.save_run(new_run(f"agent-{number}"))

        async def read_events() -> None:
            last = False
            while not last:
                last, before = done, acknowledged
                found = [e.sequence async for e in storage.iter_events(run.id, batch_size=70)]
                assert found == list(range(1, len(found) + 1))
                assert len(found) >= before
                stored = len(await storage.get_events(run.id))
                # A batch is stored completely or not at all.
                assert stored >= len(found) and stored % 5 == 0

        async def read_runs() -> None:
            last, total = False, 0
            while not last:
                last = done
                page = await storage.query_runs(RunQuery(limit=20))
                assert page.total >= total
                assert len({each.id for each in page.runs}) == min(20, page.total)
                total = page.total

        async with AsyncSQLiteStorageBackend(path) as storage:
            await storage.save_run(run)
            await asyncio.gather(
                write_events(), write_runs(), read_events(), read_events(), read_runs()
            )
            assert len(await storage.get_events(run.id)) == 300
            assert (await storage.query_runs(RunQuery())).total == 51

    execute(main())


def test_several_backends_share_a_file(path) -> None:
    async def main() -> None:
        # Many attempts, since SQLite does not queue those who wait for a lock.
        retry = RetryPolicy(max_attempts=50, initial_delay=0.01, max_delay=0.1)
        backends = [AsyncSQLiteStorageBackend(path, retry=retry) for _ in range(4)]
        shared = new_run("shared")
        await backends[0].save_run(shared)

        async def write(number: int, storage: AsyncSQLiteStorageBackend) -> AgentRun:
            run = new_run(f"backend-{number}")
            await storage.save_run(run)
            await asyncio.gather(
                *(storage.save_event(new_event(run, n, backend=number)) for n in range(1, 101)),
                *(storage.save_event(new_event(shared, number * 50 + n)) for n in range(1, 51)),
            )
            return run

        runs = await asyncio.gather(*(write(*each) for each in enumerate(backends)))
        for reader in backends:
            assert (await reader.query_runs(RunQuery())).total == len(backends) + 1
            events = await reader.get_events(shared.id)
            assert [event.sequence for event in events] == list(range(1, 201))
        for number, run in enumerate(runs):
            events = await backends[number - 1].get_events(run.id)
            assert [event.sequence for event in events] == list(range(1, 101))
            assert all(event.payload == {"backend": number} for event in events)
        assert sum(storage.stats.failed for storage in backends) == 0
        await asyncio.gather(*(storage.close() for storage in backends))

    execute(main())


def test_submitting_threads_beside_awaiting_tasks(path) -> None:
    async def main() -> None:
        recorder = TraceRecorder()
        runs = [new_run(f"agent-{number}") for number in range(5)]

        def submit(writer: str) -> None:
            for number in range(50):
                service.submit_event(new_event(runs[number % 5], writer=writer, number=number))

        async def record(writer: str) -> None:
            for number in range(50):
                await service.record_event(
                    new_event(runs[number % 5], writer=writer, number=number)
                )

        async with AsyncSQLiteStorageBackend(path, capacity=50, batch_size=20) as storage:
            service = AsyncTracingService(storage, recorder)
            await asyncio.gather(*(service.start_run(run) for run in runs))
            await asyncio.gather(
                *(asyncio.to_thread(submit, f"thread-{number}") for number in range(4)),
                *(record(f"task-{number}") for number in range(10)),
            )
            await service.flush()
            stored = {run.id: await storage.get_events(run.id) for run in runs}

        written = Counter()
        for number, run in enumerate(runs):
            assert stored[run.id] == recorder.get_events(run.id)
            assert [e.sequence for e in stored[run.id]] == list(range(1, 141))
            assert {e.payload["number"] % 5 for e in stored[run.id]} == {number}
            written.update((e.payload["writer"], e.payload["number"]) for e in stored[run.id])
        assert len(written) == 700 and set(written.values()) == {1}

    execute(main())


def test_submitted_writes_never_exceed_the_capacity(path) -> None:
    async def main() -> None:
        run, seen = new_run(), []

        def submit(writer: int) -> None:
            for number in range(1, 51):
                future = storage.submit_event(new_event(run, writer * 50 + number))
                future.add_done_callback(lambda _: seen.append(storage.stats.pending))
                seen.append(storage.stats.pending)

        async with AsyncSQLiteStorageBackend(path, capacity=3) as storage:
            await storage.save_run(run)
            async with held(storage):
                threads = [asyncio.create_task(asyncio.to_thread(submit, n)) for n in range(4)]
                while storage.stats.pending < 3:
                    await asyncio.sleep(0.001)
                await asyncio.sleep(0.05)
                assert storage.stats.pending == 3
            await asyncio.gather(*threads)
            await storage.flush()
            assert max(seen) <= 3
            events = await storage.get_events(run.id)
            assert [event.sequence for event in events] == list(range(1, 201))

    execute(main())


def test_full_queue_refuses_exactly_what_does_not_fit(path) -> None:
    async def main() -> None:
        run, refused = new_run(), 0
        async with AsyncSQLiteStorageBackend(path, capacity=5, overflow="raise") as storage:
            await storage.save_run(run)
            for turn in range(10):
                async with held(storage):
                    for number in range(8):
                        try:
                            storage.submit_event(new_event(run, turn * 8 + number))
                        except StorageQueueFullError:
                            refused += 1
                await storage.flush()
            events = await storage.get_events(run.id)
        assert refused == 30
        assert [e.sequence for e in events] == [t * 8 + n for t in range(10) for n in range(5)]

    execute(main())


def test_large_batch_is_atomic(path) -> None:
    async def main() -> None:
        run = new_run()
        events = [new_event(run, number) for number in range(1, 20_001)]
        async with AsyncSQLiteStorageBackend(path) as storage:
            await storage.save_run(run)
            with pytest.raises(StorageError):
                await storage.save_events([*events, new_event(run, 1)])
            assert await storage.get_events(run.id) == ()

            before = storage.stats
            await storage.save_events(events)
            assert storage.stats.transactions == before.transactions + 1
            assert storage.stats.written == before.written + 20_000
            found = [event.id async for event in storage.iter_events(run.id, batch_size=3000)]
            assert found == [event.id for event in events]

    execute(main())


def test_large_payloads(path) -> None:
    async def main() -> None:
        run = new_run()
        texts = [f"{number} Grüße 🎉\n" * 100_000 for number in range(4)]
        events = [new_event(run, number, text=text) for number, text in enumerate(texts)]
        async with AsyncSQLiteStorageBackend(path) as storage:
            await storage.save_run(run)
            await asyncio.gather(*(storage.save_event(event) for event in events))
            assert await storage.get_events(run.id) == tuple(events)

    execute(main())


def test_memory_of_the_queue_is_bounded(path) -> None:
    async def main() -> None:
        run = new_run()

        def submit() -> None:
            # 15 MB in total, of which the queue may hold 1 MB.
            for number in range(1500):
                storage.submit_event(new_event(run, number, text=f"{number:<10000}"))

        async with AsyncSQLiteStorageBackend(path, capacity=100) as storage:
            await storage.save_run(run)
            tracemalloc.start()
            try:
                async with held(storage):
                    thread = asyncio.create_task(asyncio.to_thread(submit))
                    while storage.stats.pending < 100:
                        await asyncio.sleep(0.001)
                await thread
                await storage.flush()
                assert tracemalloc.get_traced_memory()[1] < 7_500_000
            finally:
                tracemalloc.stop()
            assert storage.stats.written == 1501

    execute(main())


def test_threads_end_after_closing(tmp_path) -> None:
    before = set(threading.enumerate())

    async def main() -> None:
        backends = [AsyncSQLiteStorageBackend(tmp_path / f"{n}.sqlite") for n in range(8)]
        for storage in backends:
            storage.submit_run(new_run())
        started = [t for t in threading.enumerate() if t.name == "agentguard-storage"]
        assert len(set(started) - before) == 8
        await asyncio.gather(*(storage.close() for storage in backends))
        assert all(storage.stats.written == 1 for storage in backends)

    execute(main())
    for thread in set(threading.enumerate()) - before:
        thread.join(10)
        assert not thread.is_alive()


def test_benchmark_script_works(capsys) -> None:
    spec = importlib.util.spec_from_file_location("benchmark_persistence", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main(
        "--events 2 --repetitions 1 --batches 2 --history 5 --burst 20 --pending 0 3 "
        "--agents 2 --steps 2".split()
    )
    output = capsys.readouterr().out
    assert output.count("### ") == 8
    for row in ("async, 50 producers", "async, batches of 2", "3 pending", "async, submitted"):
        assert f"| {row} |" in output
