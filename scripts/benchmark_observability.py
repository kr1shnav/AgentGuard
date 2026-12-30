"""Measure run queries on a generated database, without and with the query indexes.

python scripts/benchmark_observability.py --runs 50000 --events 3
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from agentguard.storage import RunQuery, SQLiteStorageBackend
from agentguard.storage._sqlite_query import INDEXES

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
KINDS = ("llm", "tool", "step")


def fill(database: Path, runs: int, events: int) -> None:
    """Write one run per minute with the given number of events each."""
    rng = random.Random(1)

    def uuid() -> str:
        return str(UUID(int=rng.getrandbits(128)))

    def event_rows(run_id: str, started: datetime) -> Iterator[tuple[Any, ...]]:
        for sequence in range(1, events + 1):
            kind = KINDS[sequence % 3]
            end = "failed" if rng.random() < 0.01 else "completed"
            payload: dict[str, Any] = {"name": f"{kind}-{rng.randrange(40)}", "input": "x" * 600}
            if kind == "llm":
                payload["model"] = {"name": f"model-{rng.randrange(20)}"}
            event_type = f"{kind}_{'started' if sequence % 2 else end}"
            timestamp = started.isoformat()
            yield uuid(), run_id, None, sequence, event_type, timestamp, json.dumps(payload)

    with closing(sqlite3.connect(database)) as connection, connection:
        for number in range(runs):
            run_id, started = uuid(), BASE + timedelta(minutes=number, seconds=rng.random())
            finished = started + timedelta(seconds=rng.expovariate(0.1))
            metadata = {"framework": rng.choice(["a", "b", "c"]), "build": rng.randrange(500)}
            row = (
                run_id,
                f"agent-{rng.randrange(50)}",
                "failed" if rng.random() < 0.05 else "completed",
                started.isoformat(),
                finished.isoformat(),
                json.dumps(metadata),
            )
            connection.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)", row)
            connection.executemany(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)", event_rows(run_id, started)
            )


def queries(runs: int) -> dict[str, dict[str, Any]]:
    last_day = BASE + timedelta(minutes=runs) - timedelta(days=1)
    return {
        "newest 50": {},
        "last day": {"started_from": last_day},
        "agent": {"agent_name": "agent-7"},
        "agent contains": {"agent_name_contains": "agent-7"},
        "status": {"statuses": ["failed"]},
        "framework": {"frameworks": ["a"]},
        "metadata": {"metadata": {"build": 7}},
        "min duration": {"min_duration": 60},
        "sort by duration": {"sort_by": "duration"},
        "sort by agent": {"sort_by": "agent_name"},
        "sort by status": {"sort_by": "status"},
        "failures": {"has_failures": True},
        "no failures": {"has_failures": False},
        "tool": {"tool_name": "tool-7"},
        "model": {"model_name": "model-7"},
        "agent, failures": {"agent_name": "agent-7", "has_failures": True},
        "last day, tool": {"started_from": last_day, "tool_name": "tool-7"},
    }


def measure(storage: SQLiteStorageBackend, runs: int) -> dict[str, float]:
    """Return the best of three times in milliseconds for each query."""
    storage.query_runs(RunQuery())
    result = {}
    for name, values in queries(runs).items():
        query, times = RunQuery(**values), []
        for _ in range(3):
            start = time.perf_counter()
            storage.query_runs(query)
            times.append(time.perf_counter() - start)
        result[name] = min(times) * 1000
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=20_000)
    parser.add_argument("--events", type=int, default=5, help="events per run")
    options = parser.parse_args()

    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "benchmark.sqlite"
        with SQLiteStorageBackend(database) as storage:
            with closing(sqlite3.connect(database)) as connection:
                for name in INDEXES:
                    connection.execute(f"DROP INDEX {name}")
            fill(database, options.runs, options.events)
            size = database.stat().st_size
            before = measure(storage, options.runs)
        start = time.perf_counter()
        with SQLiteStorageBackend(database) as storage:
            created = time.perf_counter() - start
            growth = database.stat().st_size - size
            after = measure(storage, options.runs)

    print(f"{options.runs} runs with {options.events} events, {size / 1e6:.0f} MB")
    print(f"indexes: created in {created:.2f} s, {growth / 1e6:+.1f} MB\n")
    print(f"{'query':<18}{'without':>10}{'with':>10}  ms")
    for name, value in before.items():
        print(f"{name:<18}{value:>10.1f}{after[name]:>10.1f}")


if __name__ == "__main__":
    main()
