"""Compare the synchronous and the asynchronous SQLite backend in an event loop.

python scripts/benchmark_persistence.py --events 100 --repetitions 3

Every cell is the median of the repetitions, followed by the smallest and the
largest value. Commits depend on the disk, so compare only within one execution.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import io
import os
import platform
import sqlite3
import sys
import tempfile
import threading
import time
import tracemalloc
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from agentguard.core import AgentRun, RunStatus, TraceEvent
from agentguard.storage import AsyncSQLiteStorageBackend, RunQuery, SQLiteStorageBackend
from agentguard.tracing import AsyncTracingService, TraceRecorder, TracingService

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
PAYLOAD = {"name": "search", "input": "x" * 600}
PRODUCERS = 50
PAUSE = 0.005
LAG = ("lag p50 ms", "lag p99 ms", "lag max ms")

Values = dict[str, float]
Scenario = Callable[[Path], Awaitable[Values]]


def new_events(run: AgentRun, count: int, first: int = 1) -> list[TraceEvent]:
    return [
        TraceEvent(
            run_id=run.id, sequence=number, event_type="custom", timestamp=NOW, payload=PAYLOAD
        )
        for number in range(first, first + count)
    ]


@asynccontextmanager
async def measured_lag(result: Values) -> AsyncIterator[None]:
    """Measure how long callbacks wait for the event loop.

    A thread schedules one every millisecond, also while the loop is blocked.
    Timers of asyncio are not used, because they have steps of 15 ms on Windows.
    Blocks by Python code of less than 5 ms can be missed, as the thread needs the
    interpreter to schedule.
    """
    loop, lags, stop = asyncio.get_running_loop(), [], threading.Event()

    def arrive(sent: float) -> None:
        lags.append((time.perf_counter() - sent) * 1000)

    def send() -> None:
        while not stop.is_set():
            loop.call_soon_threadsafe(arrive, time.perf_counter())
            time.sleep(0.001)

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        # Not joined in the loop, which would add a lag of its own.
        await asyncio.to_thread(thread.join)
        await asyncio.sleep(0)
    lags.sort()
    result.update(zip(LAG, (lags[len(lags) // 2], lags[int(len(lags) * 0.99)], lags[-1])))


@contextmanager
def measured_rate(result: Values, name: str, count: int) -> Iterator[None]:
    start = time.perf_counter()
    yield
    result[name] = count / (time.perf_counter() - start)


@asynccontextmanager
async def held(storage: AsyncSQLiteStorageBackend) -> AsyncIterator[threading.Event]:
    """Stop the storage thread until the event is set, like a disk that stalls."""
    release, reached = threading.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def hold(_: SQLiteStorageBackend) -> None:
        loop.call_soon_threadsafe(reached.set)
        release.wait()

    task = asyncio.ensure_future(storage._execute(hold))
    await reached.wait()
    try:
        yield release
    finally:
        release.set()
        await task


async def in_parallel(
    items: list, producers: int, write: Callable[[object], Awaitable[None]]
) -> None:
    async def produce(part: list) -> None:
        for item in part:
            await write(item)

    async with asyncio.TaskGroup() as group:
        for number in range(producers):
            group.create_task(produce(items[number::producers]))


# Events and runs


def write_sync(kind: str, count: int, producers: int) -> Scenario:
    async def scenario(path: Path | str) -> Values:
        result: Values = {}
        with SQLiteStorageBackend(path) as storage:
            items, save = prepare(kind, count, storage)

            async def write(item: object) -> None:
                save(item)
                await asyncio.sleep(0)

            async with measured_lag(result):
                with measured_rate(result, "per second", count):
                    await in_parallel(items, producers, write)
        return result

    return scenario


def prepare(kind: str, count: int, storage: SQLiteStorageBackend) -> tuple[list, Callable]:
    if kind == "runs":
        return [AgentRun(agent_name="a") for _ in range(count)], storage.save_run
    run = AgentRun(agent_name="a")
    storage.save_run(run)
    return new_events(run, count), storage.save_event


def write_async(kind: str, count: int, producers: int) -> Scenario:
    """Write with the given number of tasks, or submit if there are none."""

    async def scenario(path: Path | str) -> Values:
        result: Values = {}
        async with AsyncSQLiteStorageBackend(path) as storage:
            run = AgentRun(agent_name="a")
            await storage.save_run(run)
            if kind == "runs":
                items: list = [AgentRun(agent_name="a") for _ in range(count)]
                save, submit = storage.save_run, storage.submit_run
            else:
                items = new_events(run, count)
                save, submit = storage.save_event, storage.submit_event
            async with measured_lag(result):
                with measured_rate(result, "per second", count):
                    if producers:
                        await in_parallel(items, producers, save)
                    else:
                        for item in items:
                            submit(item)
                            await asyncio.sleep(0)
                        await storage.flush()
        return result

    return scenario


async def idle(_: Path) -> Values:
    result: Values = {}
    async with measured_lag(result):
        await asyncio.sleep(0.3)
    return result


def batches(size: int, asynchronous: bool) -> Scenario:
    """Write ten batches."""

    async def scenario(path: Path) -> Values:
        result: Values = {}
        run = AgentRun(agent_name="a")
        parts = [new_events(run, size, number * size + 1) for number in range(10)]
        if asynchronous:
            async with AsyncSQLiteStorageBackend(path) as storage:
                await storage.save_run(run)
                async with measured_lag(result):
                    with measured_rate(result, "per second", 10 * size):
                        for part in parts:
                            await storage.save_events(part)
        else:
            with SQLiteStorageBackend(path) as storage:
                storage.save_run(run)
                async with measured_lag(result):
                    with measured_rate(result, "per second", 10 * size):
                        for part in parts:
                            storage.save_events(part)
                            await asyncio.sleep(0)
        return result

    return scenario


# Queries


def queries(asynchronous: bool, size: int) -> Scenario:
    async def scenario(path: Path) -> Values:
        run = AgentRun(agent_name="a")
        with SQLiteStorageBackend(path) as storage:
            storage.save_run(run)
            storage.save_events(new_events(run, size))
        with sqlite3.connect(path) as connection:
            connection.executemany(
                "INSERT INTO runs VALUES (?, 'a', 'completed', ?, ?, '{}')",
                [(str(AgentRun(agent_name="a").id), NOW.isoformat(), None) for _ in range(size)],
            )
        connection.close()

        async def latency(call: Callable[[], object], count: int) -> float:
            times = []
            for _ in range(count):
                start = time.perf_counter()
                value = call()
                if asynchronous:
                    await value
                times.append((time.perf_counter() - start) * 1000)
            return median(times)

        storage = AsyncSQLiteStorageBackend(path) if asynchronous else SQLiteStorageBackend(path)
        try:
            await latency(lambda: storage.query_runs(RunQuery()), 1)
            return {
                "get_run ms": await latency(lambda: storage.get_run(run.id), 50),
                f"get_events ({size}) ms": await latency(lambda: storage.get_events(run.id), 5),
                "query_runs (50) ms": await latency(lambda: storage.query_runs(RunQuery()), 20),
            }
        finally:
            closing = storage.close()
            if asynchronous:
                await closing

    return scenario


# Queue


def memory(capacity: int, count: int) -> Scenario:
    """Submit events in a thread while the storage thread makes no progress."""

    async def scenario(path: Path) -> Values:
        run, most = AgentRun(agent_name="a"), 0
        async with AsyncSQLiteStorageBackend(path, capacity=capacity) as storage:
            await storage.save_run(run)

            def produce() -> None:
                for number in range(1, count + 1):
                    storage.submit_event(*new_events(run, 1, number))

            tracemalloc.start()
            try:
                async with held(storage) as release:
                    producer = asyncio.create_task(asyncio.to_thread(produce))
                    while storage.stats.pending < min(capacity, count) and not producer.done():
                        await asyncio.sleep(0.001)
                    # A producer that is not stopped by the limit would exceed it now.
                    await asyncio.sleep(0.05)
                    most = storage.stats.pending
                    release.set()
                    await producer
                await storage.flush()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        return {"most pending": most, "peak MB": peak / 1e6}

    return scenario


def closing(pending: int) -> Scenario:
    async def scenario(path: Path) -> Values:
        run = AgentRun(agent_name="a")
        storage = AsyncSQLiteStorageBackend(path, capacity=max(pending, 1))
        await storage.save_run(run)
        async with held(storage) as release:
            for event in new_events(run, pending):
                storage.submit_event(event)
            start = time.perf_counter()
            release.set()
            await storage.close()
            return {"close() ms": (time.perf_counter() - start) * 1000}

    return scenario


# Agents


def agents(mode: str, runs: int, events: int) -> Scenario:
    """Execute runs which wait for a model or tool between their events."""

    async def scenario(path: Path) -> Values:
        result: Values = {}
        recorder = TraceRecorder()

        async def without_storage(run: AgentRun) -> None:
            for event in new_events(run, events):
                await asyncio.sleep(PAUSE)
                recorder.record(event)

        async def synchronous(run: AgentRun) -> None:
            service.start_run(run)
            for event in new_events(run, events):
                await asyncio.sleep(PAUSE)
                service.record_event(event)
            service.complete_run(run)

        async def awaited(run: AgentRun) -> None:
            await service.start_run(run)
            for event in new_events(run, events):
                await asyncio.sleep(PAUSE)
                await service.record_event(event)
            await service.complete_run(run)

        async def submitted(run: AgentRun) -> None:
            await service.start_run(run)
            for event in new_events(run, events):
                await asyncio.sleep(PAUSE)
                service.submit_event(event)
            await service.flush(run.id)
            await service.complete_run(run)

        async def execute(agent: Callable[[AgentRun], Awaitable[None]]) -> None:
            async with measured_lag(result):
                start = time.perf_counter()
                async with asyncio.TaskGroup() as group:
                    for number in range(runs):
                        run = AgentRun(
                            agent_name=f"agent-{number}", status=RunStatus.RUNNING, started_at=NOW
                        )
                        group.create_task(agent(run))
                result["total ms"] = (time.perf_counter() - start) * 1000

        if mode == "none":
            await execute(without_storage)
        elif mode == "sync":
            with SQLiteStorageBackend(path) as storage:
                service = TracingService(storage, recorder)
                await execute(synchronous)
        else:
            async with AsyncSQLiteStorageBackend(path) as storage:
                service = AsyncTracingService(storage, recorder)
                await execute(awaited if mode == "awaited" else submitted)
        return result

    return scenario


def tables(options: argparse.Namespace) -> dict[str, dict[str, Scenario]]:
    count, runs, large = options.events, max(options.events // 2, 1), options.events * 10

    def in_memory(scenario: Callable) -> Scenario:
        return lambda _: scenario(":memory:")

    return {
        "Events in a file": {
            "no writes": idle,
            "sync, 1 producer": write_sync("events", count, 1),
            "async, 1 producer": write_async("events", count, 1),
            f"sync, {PRODUCERS} producers": write_sync("events", count, PRODUCERS),
            f"async, {PRODUCERS} producers": write_async("events", large, PRODUCERS),
            "async, submit and flush": write_async("events", large, 0),
        },
        "Events in memory": {
            "sync, 1 producer": in_memory(write_sync("events", count, 1)),
            "async, 1 producer": in_memory(write_async("events", count, 1)),
            f"async, {PRODUCERS} producers": in_memory(write_async("events", large, PRODUCERS)),
        },
        "New runs in a file": {
            "sync, 1 producer": write_sync("runs", runs, 1),
            "async, 1 producer": write_async("runs", runs, 1),
            f"async, {PRODUCERS} producers": write_async("runs", runs * 5, PRODUCERS),
        },
        "Events with save_events": {
            f"{name}, batches of {size}": batches(size, name == "async")
            for size in options.batches
            for name in ("sync", "async")
        },
        "Latency of single queries": {
            "sync": queries(False, options.history),
            "async": queries(True, options.history),
        },
        f"Memory while {options.burst} events are submitted and the disk stalls": {
            f"capacity {capacity}": memory(capacity, options.burst)
            for capacity in (1000, max(100_000, options.burst))
        },
        "Closing with pending events": {
            f"{pending} pending": closing(pending) for pending in options.pending
        },
        f"{options.agents} concurrent agents, {options.steps} events each, "
        f"{PAUSE * 1000:.0f} ms between events": {
            "no storage": agents("none", options.agents, options.steps),
            "sync": agents("sync", options.agents, options.steps),
            "async, awaited": agents("awaited", options.agents, options.steps),
            "async, submitted": agents("submitted", options.agents, options.steps),
        },
    }


def number(value: float) -> str:
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}" if value >= 1 else f"{value:.2f}"


def print_table(title: str, rows: dict[str, list[Values]]) -> None:
    columns = list(dict.fromkeys(name for values in rows.values() for name in values[0]))
    # The rate or total first, and the lag after it.
    columns.sort(key=lambda name: name in LAG)
    print(f"\n### {title}\n")
    print("| |", " | ".join(columns), "|")
    print("| --- |", " | ".join("---:" for _ in columns), "|")
    for name, repetitions in rows.items():
        cells = []
        for column in columns:
            values = [each[column] for each in repetitions if column in each]
            spread = f"{number(min(values))}–{number(max(values))}" if values else ""
            cells.append(f"{number(median(values))} ({spread})" if values else "–")
        print(f"| {name} |", " | ".join(cells), "|")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=int, default=100, help="events of the slowest variants")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--limit", type=float, default=55, help="seconds which further repetitions may not exceed"
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--history", type=int, default=1000, help="events and runs to query")
    parser.add_argument("--burst", type=int, default=5000, help="events of the memory test")
    parser.add_argument("--pending", type=int, nargs="+", default=[0, 100, 1000, 5000])
    parser.add_argument("--agents", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10, help="events of each agent")
    options = parser.parse_args(arguments)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    started = time.perf_counter()
    scenarios = tables(options)
    results = {title: {name: [] for name in variants} for title, variants in scenarios.items()}
    completed = 0
    for repetition in range(options.repetitions):
        elapsed = time.perf_counter() - started
        if completed and elapsed + elapsed / completed > options.limit:
            break
        for title, variants in scenarios.items():
            # Alternating the order spreads slow phases of the disk over the variants.
            order = list(variants.items())[:: -1 if repetition % 2 else 1]
            for name, scenario in order:
                gc.collect()
                with tempfile.TemporaryDirectory() as directory:
                    values = asyncio.run(scenario(Path(directory) / "benchmark.sqlite"))
                results[title][name].append(values)
        completed += 1

    print(
        f"Python {platform.python_version()}, SQLite {sqlite3.sqlite_version}, "
        f"{platform.system()} {platform.release()}, {os.cpu_count()} CPUs"
    )
    print(f"{completed} of {options.repetitions} repetitions: median (smallest–largest)")
    for title, rows in results.items():
        print_table(title, rows)
    print(f"\nFinished in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
