# Asynchronous Persistence

`AsyncTracingService` and `AsyncSQLiteStorageBackend` store runs and events without blocking the event loop. One thread per backend does the database work. Writes that are waiting at the same time are committed together.

This guide shows how to use them. What happens when something fails is in [Reliability](reliability.md). The reasons for the design are in the [architecture](async-storage-architecture.md).

## When to use it

Use it if your agents run in an event loop and one of these is true:

- The loop also serves other work, such as requests or other agents. With the synchronous backend, each write stops the loop until it is committed. If another connection locks the database, this can take five seconds.
- Many runs are recorded at the same time. Their writes can share transactions.

The synchronous `TracingService` and `SQLiteStorageBackend` are enough for scripts, tests, synchronous programs, and an event loop that runs one agent and nothing else. They remain supported, and are simpler: when a write returns, it is stored.

A single run that awaits each event gets no shared transactions, because there is never a second write waiting. See [Performance](performance.md) for measurements.

Nothing has to be installed. The asynchronous backend uses the `sqlite3` module and SQLAlchemy, like the synchronous one. The database file is the same too.

## Recording a run

The coroutines of `AsyncTracingService` have the names of the `TracingService` methods. When one returns, its data is stored.

```python
import asyncio
from datetime import datetime, timezone

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder


async def main() -> None:
    async with create_async_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        service = AsyncTracingService(storage, TraceRecorder())

        run = start_run(AgentRun(agent_name="support"))
        await service.start_run(run)
        for text in ("Hello", "How can I help?"):
            event = TraceEvent(
                run_id=run.id,
                sequence=0,  # Replaced by the recorder.
                event_type="agent_message",
                timestamp=datetime.now(timezone.utc),
                payload={"text": text},
            )
            await service.record_event(event)
        await service.complete_run(run)

        print((await service.get_run(run.id)).status)
        for event in await service.get_events(run.id):
            print(event.sequence, event.payload["text"])


asyncio.run(main())
```

```text
completed
1 Hello
2 How can I help?
```

`async with` opens the database and closes it at the end. Without it, the first operation opens the database, and you must call `await storage.close()` yourself.

Use one backend for the whole application, not one per run. It can be used from several threads and event loops.

## Using the storage directly

The backend has the operations of the synchronous one as coroutines, and `save_events`, which stores several events in one transaction. It does not assign sequences; that is done by the `TraceRecorder` of a service.

```python
import asyncio
from datetime import datetime, timezone

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import RunQuery, create_async_storage_backend


async def main() -> None:
    async with create_async_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        run = start_run(AgentRun(agent_name="importer"))
        await storage.save_run(run)
        await storage.save_events(
            TraceEvent(
                run_id=run.id,
                sequence=number,
                event_type="custom",
                timestamp=datetime.now(timezone.utc),
            )
            for number in range(1, 4)
        )

        page = await storage.query_runs(RunQuery(agent_name="importer"))
        print(page.total, page.runs[0].status)
        async for event in storage.iter_events(run.id):
            print(event.sequence, event.event_type)


asyncio.run(main())
```

```text
1 running
1 custom
2 custom
3 custom
```

`query_runs` takes the same [filters](querying.md#filters) as the synchronous method. `iter_events` is used with `async for` and is not awaited.

## Configuration

`create_async_storage_backend(config, **options)` takes the location from a `StorageConfig`, as `create_storage_backend` does: an explicit path or URL, then `AGENTGUARD_DATABASE_URL`, then `~/.agentguard/agentguard.sqlite`. It creates the directory of a path if it is missing. The options are those of `AsyncSQLiteStorageBackend`:

| Option | Default | Meaning |
| --- | --- | --- |
| `capacity` | `1000` | Number of pending runs and events at which submitting waits or raises |
| `batch_size` | `100` | Most runs and events in one transaction. One call of `save_events` is never split, even if it has more |
| `overflow` | `"block"` | What `submit_event` does when the queue is full: `"block"` waits for space, `"raise"` raises `StorageQueueFullError` |
| `retry` | `RetryPolicy()` | How often an operation is repeated while the database is locked; see [Retries](reliability.md#retries) |
| `busy_timeout` | `1.0` | Seconds for which SQLite itself waits for a lock in each attempt. `None` leaves this to the `timeout` of the database URL |

```python
import asyncio

from agentguard.config import StorageConfig
from agentguard.storage import RetryPolicy, create_async_storage_backend


async def main() -> None:
    storage = create_async_storage_backend(
        StorageConfig("data/agentguard.sqlite"),
        capacity=5000,
        overflow="raise",
        retry=RetryPolicy(max_attempts=8, max_delay=1.0),
    )
    async with storage:
        print(await storage.list_run_ids())


asyncio.run(main())
```

```text
()
```

The defaults are explained in [Performance](performance.md#default-settings). Raise `capacity` if short bursts block, and remember that a full queue is also what is lost if the process is killed.

An in-memory database, from `StorageConfig.in_memory()`, belongs to one backend and is gone when it is closed.

## Awaiting and submitting

There are two ways to write an event.

| | `await service.record_event(event)` | `service.submit_event(event)` |
| --- | --- | --- |
| Returns | When the event is stored | When the event is in the queue |
| Can be called from | A coroutine | Any thread, with or without an event loop |
| A failure is raised by | The call itself | `await service.flush()` |
| If the process is killed | A returned event is stored | Events in the queue are lost |

Await if you need to know that the event is stored, or if you are not sure. Submit in synchronous callbacks, and where the producer must not wait for the disk.

Submitted events need a `flush()`. It waits for them, and raises an `ExceptionGroup` with the failures that were not raised before. `flush(run_id)` does this for one run.

```python
import asyncio
from datetime import datetime, timezone

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder


async def main() -> None:
    async with create_async_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        service = AsyncTracingService(storage, TraceRecorder())
        run = start_run(AgentRun(agent_name="callbacks"))
        await service.start_run(run)

        def on_token(token: str) -> None:  # A callback that cannot await.
            service.submit_event(
                TraceEvent(
                    run_id=run.id,
                    sequence=0,
                    event_type="custom",
                    timestamp=datetime.now(timezone.utc),
                    payload={"token": token},
                )
            )

        for token in ("a", "b", "c"):
            on_token(token)
        await service.flush(run.id)
        await service.complete_run(run)
        print([event.payload["token"] for event in await service.get_events(run.id)])


asyncio.run(main())
```

```text
['a', 'b', 'c']
```

Some details:

- `submit_event` and `submit_run` block the calling thread if the queue is full. In a callback on the event loop, this blocks the loop. With `overflow="raise"`, `submit_event` raises instead. `submit_run` always waits, because a run without its final state is worse than a delay.
- `settle()` waits like `flush()`, but returns the failures as a list. `settle_blocking()` is the same for synchronous code.
- `storage.submit_event()` returns a `concurrent.futures.Future`. A failure is raised by its `result()`. `storage.flush()` waits, but raises no failures of others.
- Callbacks of such a future run in the storage thread. Keep them short. Submitting there raises if the queue is full, and waiting for the storage there raises `StorageError`.
- If you register the service with an `EventDispatcher`, use `dispatch_async`.

## With the framework adapters

Each adapter takes an `AsyncTracingService` in place of a `TracingService`. Nothing else changes in your code, and the events are the same.

The run and `run_started` are stored before the framework is called. When the call returns, the run is stored, or its failures are reported as before.

### LangChain

```python
import asyncio
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder


async def double(value: int) -> int:
    return value * 2


async def main() -> None:
    async with create_async_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = LangChainAdapter(AsyncTracingService(storage, TraceRecorder()))
        handles = [adapter.observe(RunnableLambda(double), run_id=uuid4()) for _ in range(3)]
        print(await asyncio.gather(*(h.ainvoke(n) for n, h in enumerate(handles))))
        print({handle.recorded_run.status.value for handle in handles})


asyncio.run(main())
```

```text
[0, 2, 4]
{'completed'}
```

### LangGraph

```python
import asyncio
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from agentguard.config import StorageConfig
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.storage import create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder


class State(TypedDict):
    value: int


async def increment(state: State) -> State:
    return {"value": state["value"] + 1}


builder = StateGraph(State)
builder.add_node("increment", increment)
builder.add_edge(START, "increment")
builder.add_edge("increment", END)
graph = builder.compile()


async def main() -> None:
    async with create_async_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = LangGraphAdapter(AsyncTracingService(storage, TraceRecorder()))
        run_id = uuid4()
        await adapter.observe(graph, run_id=run_id).aconsume({"value": 1})
        print([event.event_type for event in await storage.get_events(run_id)])


asyncio.run(main())
```

```text
['run_started', 'step_completed', 'run_completed']
```

This adapter awaits the storage of each stream item before it requests the next one. A storage failure interrupts the consumption, as with the synchronous service.

### OpenAI Agents SDK

```python
import asyncio
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder

set_trace_processors([])  # Do not send traces to OpenAI.


async def main() -> None:
    agent = Agent(name="geographer", model=ScriptedModel([[assistant_message("Paris")]]))
    async with create_async_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = OpenAIAgentsAdapter(AsyncTracingService(storage, TraceRecorder()))
        run_id = uuid4()
        result = await adapter.observe(agent, run_id=run_id).run("Capital of France?")
        print(result.final_output)
        print((await storage.get_run(run_id)).status)


asyncio.run(main())
```

```text
Paris
completed
```

### Which methods block

The synchronous methods also accept the asynchronous service. They block the calling thread where the asynchronous ones await, so do not call them in an event loop.

| Adapter | Awaits the storage | Blocks the calling thread |
| --- | --- | --- |
| LangChain | `ainvoke`, `astream`, `aclose` | `invoke`, `stream`, `close` |
| LangGraph | `aconsume`, `aclose` | `consume`, `close` |
| OpenAI Agents SDK | `run`, `stream_events` of the stream, `aclose` | `run_sync`, `run_streamed`, `close` |

In three more cases, the event loop is blocked for a moment:

- **`run_streamed`** is not a coroutine in the SDK. It blocks while the start of the run is stored. The events of the stream are then handled without blocking.
- **An abandoned stream.** If you stop iterating an OpenAI Agents SDK stream, no caller is left who could await. When the execution ends in the background, the end of the run is stored in a callback, which blocks.
- **Cancellation.** If a call is cancelled while the start or the end of its run is being stored, the adapter first completes this and then raises `CancelledError`. It blocks while it does so.

These writes are short unless the database is locked. Then the block lasts until the lock is released or the [retries](reliability.md#retries) are used up.

A callback also blocks if the queue is full. With `overflow="raise"`, it does not, and the lost event is in `handle.failures`.

Adapters need a storage that implements `WriteBehindStorage`, as `AsyncSQLiteStorageBackend` does. With another one, the adapter raises `AdapterError` when it is created.

## Both backends on one file

Both backends use the same tables, so one file can be used by both at the same time, also from different processes. The CLI can read it while your application writes. SQLite allows one writer at a time:

- The asynchronous backend repeats a write that finds the database locked, as its [retry policy](reliability.md#retries) says.
- The synchronous backend waits for up to about five seconds, or for its `busy_timeout`, and then raises `TransientStorageError`.

Another connection sees an event when it is committed. An event that is still in the queue is visible only to operations of the same asynchronous backend, which run after it.

## Migrating

Existing databases need no change. In your code:

| Synchronous | Asynchronous |
| --- | --- |
| `create_storage_backend(config)` | `create_async_storage_backend(config)` |
| `SQLiteStorageBackend(path)` | `AsyncSQLiteStorageBackend(path)` |
| `with storage:` | `async with storage:` |
| `storage.close()` | `await storage.close()` |
| `TracingService(storage, recorder)` | `AsyncTracingService(storage, recorder)` |
| `service.record_event(event)` | `await service.record_event(event)` |
| `handle.close()` | `await handle.aclose()` |

You can migrate one part of an application at a time, since both can use one file.

Change the backend and the service together. Each service raises a `TypeError` if it is given the other kind of backend, and so do the functions in `agentguard.observability` if they are given an asynchronous one. `isinstance` compares only the names of methods, so an asynchronous backend is also an instance of `StorageBackend`. To tell them apart, test for `AsyncStorageBackend` first.

## Reading traces

The asynchronous backend reads runs and events itself. `build_trace` turns them into a trace, and [metrics](metrics.md) and failures are computed from that without a storage.

`load_trace`, `iter_run_events`, and `write_trace` need a synchronous backend. Open one on the same file, in another thread so that it does not block the loop.

```python
import asyncio
from datetime import datetime, timezone
from uuid import UUID

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.observability import build_trace, compute_metrics, load_trace
from agentguard.storage import create_async_storage_backend, create_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder

CONFIG = StorageConfig("agentguard.sqlite")


def count_spans(run_id: UUID) -> int:
    with create_storage_backend(CONFIG) as storage:
        return len(load_trace(storage, run_id).spans)


async def main() -> None:
    async with create_async_storage_backend(CONFIG) as storage:
        service = AsyncTracingService(storage, TraceRecorder())
        run = start_run(AgentRun(agent_name="reader"))
        await service.start_run(run)
        step = AgentRun(agent_name="step").id
        for event_type in ("tool_started", "tool_completed"):
            await service.record_event(
                TraceEvent(
                    run_id=run.id,
                    step_id=step,
                    sequence=0,
                    event_type=event_type,
                    timestamp=datetime.now(timezone.utc),
                    payload={"name": "search"},
                )
            )
        run = await service.complete_run(run)

        trace = build_trace(run, await storage.get_events(run.id))
        print([tool.name for tool in compute_metrics(trace).tools])
        print(await asyncio.to_thread(count_spans, run.id))


asyncio.run(main())
```

```text
['search']
1
```

`service.get_live_trace(run_id)` returns the events that the recorder has accepted, whether they are stored or not.

## Statistics

`storage.stats` is a snapshot of counters since the backend was created. Use it to watch the queue and to notice failures.

| Field | Meaning |
| --- | --- |
| `pending` | Runs and events that were accepted and are not finished |
| `written` | Runs and events that were stored |
| `failed` | Runs and events that were not stored |
| `retries` | Repeated attempts of any operation, reads included |
| `transactions` | Committed transactions that wrote or deleted something |

A write that was cancelled before it started is in none of them. If `pending` stays near `capacity`, events arrive faster than they are stored. If `retries` grows, another connection often holds the lock.

Each failed write is also logged as a warning of the logger `agentguard.storage._worker`, with the ID of the record and the type of the error, but without content.

## Writing your own backend

A backend for another database implements a protocol. It does not inherit from it.

| Protocol | Methods | Needed for |
| --- | --- | --- |
| `AsyncStorageBackend` | The coroutines of the [storage operations](storage-architecture.md#storage-interface), with `save_events`, `flush`, and `close` | `AsyncTracingService` |
| `WriteBehindStorage` | Also `submit_run` and `submit_event` | `submit_event` of the service, and the adapters |
| `AsyncQueryableStorage` | Also `query_runs` and `iter_events` | Searching runs, reading long histories |

These rules are not checked, but the service relies on them:

- When a write returns, or its future completes, the data is stored. If it is cancelled, it has its full effect or none.
- Operations take effect in the order in which they were started. Otherwise an event can arrive before its run.
- `submit_run` and `submit_event` can be called from any thread, also without an event loop.
- An unknown run raises `StorageNotFoundError`. Other failures raise `StorageError`, or `TransientStorageError` if a repetition can help.
- Sequences are stored as they are, and events are returned in their order.

A driver that is itself asynchronous needs no thread for `AsyncStorageBackend`. This example keeps everything in memory and implements `WriteBehindStorage` too:

```python
import asyncio
from collections.abc import Iterable
from concurrent.futures import Future
from datetime import datetime, timezone
from threading import RLock
from uuid import UUID

from agentguard.core import AgentRun, Trace, TraceEvent, start_run
from agentguard.storage import StorageError, StorageNotFoundError, WriteBehindStorage
from agentguard.tracing import AsyncTracingService, TraceRecorder


class MemoryStorage:
    def __init__(self) -> None:
        self._runs: dict[UUID, AgentRun] = {}
        self._events: dict[UUID, dict[int, TraceEvent]] = {}
        self._lock = RLock()

    def submit_run(self, run: AgentRun) -> Future[None]:
        with self._lock:
            self._runs[run.id] = run.model_copy(deep=True)
            self._events.setdefault(run.id, {})
        return self._finished()

    def submit_event(self, event: TraceEvent) -> Future[None]:
        try:
            self._append([event])
        except StorageError as error:
            return self._finished(error)
        return self._finished()

    async def save_run(self, run: AgentRun) -> None:
        self.submit_run(run)

    async def save_event(self, event: TraceEvent) -> None:
        self._append([event])

    async def save_events(self, events: Iterable[TraceEvent]) -> None:
        self._append(list(events))

    async def get_run(self, run_id: UUID) -> AgentRun:
        with self._lock:
            self._check(run_id)
            return self._runs[run_id].model_copy(deep=True)

    async def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        with self._lock:
            self._check(run_id)
            return tuple(event for _, event in sorted(self._events[run_id].items()))

    async def get_trace(self, run_id: UUID) -> Trace:
        return Trace(run_id=run_id, events=list(await self.get_events(run_id)))

    async def list_run_ids(self) -> tuple[UUID, ...]:
        with self._lock:
            return tuple(sorted(self._runs))

    async def delete_run(self, run_id: UUID) -> None:
        with self._lock:
            self._check(run_id)
            del self._runs[run_id], self._events[run_id]

    async def clear(self) -> None:
        with self._lock:
            self._runs.clear()
            self._events.clear()

    async def flush(self) -> None:
        """Nothing is ever pending."""

    async def close(self, timeout: float | None = None) -> None:
        """There is nothing to release."""

    def _append(self, events: list[TraceEvent]) -> None:
        with self._lock:
            keys = {(event.run_id, event.sequence) for event in events}
            for run_id, sequence in keys:
                self._check(run_id)
                if sequence in self._events[run_id]:
                    raise StorageError(f"sequence {sequence} is already stored")
            if len(keys) < len(events):
                raise StorageError("a sequence occurs twice")
            for event in events:
                self._events[event.run_id][event.sequence] = event

    def _check(self, run_id: UUID) -> None:
        if run_id not in self._runs:
            raise StorageNotFoundError(f"run {run_id} is not stored")

    @staticmethod
    def _finished(error: Exception | None = None) -> Future[None]:
        future: Future[None] = Future()
        if error is None:
            future.set_result(None)
        else:
            future.set_exception(error)
        return future


async def main() -> None:
    storage = MemoryStorage()
    print(isinstance(storage, WriteBehindStorage))
    service = AsyncTracingService(storage, TraceRecorder())
    run = start_run(AgentRun(agent_name="memory"))
    service.submit_run(run)
    service.submit_event(
        TraceEvent(
            run_id=run.id,
            sequence=0,
            event_type="custom",
            timestamp=datetime.now(timezone.utc),
        )
    )
    await service.flush()
    print([event.sequence for event in (await service.get_trace(run.id)).events])


asyncio.run(main())
```

```text
True
[1]
```
