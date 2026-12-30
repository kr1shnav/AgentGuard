# Reliability

This guide describes what happens to traces when something fails: which failures are repeated, what you see, what can be lost, and how to end a program without losing data. It is about the asynchronous backend and `AsyncTracingService`; see [Asynchronous Persistence](async-persistence.md) for their use. The differences to the synchronous backend are in [a section of their own](#the-synchronous-backend).

## What is guaranteed

- **An awaited write is stored.** `await service.record_event(event)` and `await storage.save_event(event)` return after the transaction was committed.
- **A write is complete or absent.** An event is never stored in part. `save_events` stores all of its events or none.
- **An event is stored at most once.** Its ID, and its sequence within the run, are unique in the database.
- **A failure is reported** by the call, by `flush()`, or in `handle.failures`, and it is logged. The exception is a process that is killed.

Delivery is **not exactly-once**. An event can be missing, because the process was killed or because the database could not be written for too long. AgentGuard does not repeat such an event later on its own.

## Failures

| Failure | What happens | What you see | What to do |
| --- | --- | --- | --- |
| Database locked for a short time | The transaction is rolled back and [repeated](#retries) | Nothing, except `stats.retries` and a delay | Nothing |
| Database locked for longer | The write fails after the last attempt | `TransientStorageError` | [Recover the run](#recovering-a-run) when the lock is gone |
| Permanent error, such as a full disk or a read-only file | The write fails at once and is not repeated | `StorageError`, with the reason in `__cause__` | Correct the cause, then recover the run |
| Payload that cannot be stored as JSON | The event is refused at once. The recorder of a service keeps it | `StorageError`, caused by a `TypeError` or `ValueError`, from the call that writes or submits | Convert the content before you record it. Such an event cannot be recovered |
| Database cannot be opened | The operation fails. The next one tries to open it again | `StorageError`, from `async with` or from the first operation | Correct the path or the permissions |
| One invalid write among valid ones in a transaction | The invalid one fails alone. The others are stored | `StorageError` for this write only | Correct this record |
| One invalid event in a call of `save_events` | None of its events is stored | `StorageError` from this call | Correct the event and call again |
| Queue full, `overflow="block"` | `submit_event` waits for space | A delay of the calling thread | Raise `capacity`, or produce fewer events |
| Queue full, `overflow="raise"` | The event is not stored. The recorder has it | `StorageQueueFullError` from `submit_event` | Recover the run |
| `await storage.save_event()` is cancelled | The write is withdrawn if it has not started. Otherwise it completes | `CancelledError`. You cannot tell which | Read the event if you need to know |
| `await service.record_event()` is cancelled | The write continues, since the event has a sequence. If the event loop ends too, a write that has not started is withdrawn and reported as interrupted | `CancelledError`. A failure is raised by `flush()` | Call `flush()` |
| Timeout of `close()` expires | Waiting writes fail. The running ones cannot be stopped | `StorageError` from `close()`, with both numbers | See [Shutting down](#shutting-down) |
| Program ends without `close()` | Waiting writes are completed for at most ten seconds | An error in the log if writes were lost | Close the backend |
| Process killed, or power lost | Writes that were not committed are lost | Nothing. The run may remain `running` | Await important events; see [What can be lost](#what-can-be-lost) |
| Event or sequence stored twice | The second write fails. The first is unchanged | `StorageError`, caused by an `IntegrityError` | Nothing, if it is the same event |
| Event stored before its run | The write fails | `StorageNotFoundError` | Store the run first, or recover the run |
| Events stored in another order than recorded | They are read in the order of their sequences | Nothing | Nothing |
| Backend used in a forked process | It is refused, because the storage thread exists only in the parent | `StorageError` | Create the backend in the child |
| Backend used after `close()` | It is refused | `StorageClosedError` | Create a new backend |
| Storage thread fails unexpectedly | All waiting and all later operations fail | `StorageError`: the storage thread failed | Create a new backend, and report the logged error |

All of these exceptions except `CancelledError` are subclasses of `StorageError`. Failures of submitted writes are collected: `flush()` raises them together in an `ExceptionGroup`, each of them once. `storage.close()` and `storage.flush()` do not raise them, so call `service.flush()` before you close.

A framework adapter reports failures as described in its guide. LangChain and the OpenAI Agents SDK continue the execution and raise afterwards, and LangGraph stops.

## Retries

Only a locked or busy database is a transient failure. The backend rolls the transaction back and tries again. This cannot store an event twice.

| Field of `RetryPolicy` | Default | Meaning |
| --- | --- | --- |
| `max_attempts` | `5` | Attempts, including the first one. `1` disables repetition |
| `initial_delay` | `0.1` | Seconds before the second attempt |
| `multiplier` | `2.0` | Factor by which the delay grows |
| `max_delay` | `2.0` | Longest delay in seconds |

In each attempt, SQLite itself waits for the lock for up to `busy_timeout`, which is one second by default. An operation on a database that stays locked therefore fails after:

```text
5 attempts x 1.0 s + delays of 0.1 + 0.2 + 0.4 + 0.8 s = 6.5 s
```

This is the usual case, and not an exact limit:

- SQLite adds up the pauses that it asks for, not the time that they take. On a Windows machine the operation failed after about 7.5 seconds.
- An attempt can wait twice, at its start for another writer and at its commit for a reader. If this happens in each attempt, the sum is 11.5 seconds.

The time counts from the start of the operation. Operations before it in the queue wait for the lock too, each group of them for as long as this. Later operations are not tried first, because an event must not be stored before its run.

The first operation also opens the database. This is repeated in the same way.

There is no way to repeat other failures automatically, since a repetition would fail again.

## Recovering a run

The recorder keeps the events that could not be stored. `recover_run` waits for pending writes of the run, stores the run as you pass it, and stores the recorded events which are missing in the database.

This example locks the database from another connection, so that an event is lost.

```python
import asyncio
import sqlite3
from datetime import datetime, timezone

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import RetryPolicy, StorageError, create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder


async def main() -> None:
    config = StorageConfig("agentguard.sqlite")
    no_retry = RetryPolicy(max_attempts=1)
    async with create_async_storage_backend(config, retry=no_retry, busy_timeout=0) as storage:
        service = AsyncTracingService(storage, TraceRecorder())
        run = start_run(AgentRun(agent_name="support"))
        await service.start_run(run)

        def submit(text: str) -> None:
            service.submit_event(
                TraceEvent(
                    run_id=run.id,
                    sequence=0,
                    event_type="agent_message",
                    timestamp=datetime.now(timezone.utc),
                    payload={"text": text},
                )
            )

        other = sqlite3.connect("agentguard.sqlite", isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        submit("Hello")
        try:
            await service.flush(run.id)
        except* StorageError as group:
            print([type(error).__name__ for error in group.exceptions])
        other.execute("ROLLBACK")
        other.close()

        submit("Goodbye")
        run = await service.complete_run(run)
        await service.flush(run.id)
        print([event.sequence for event in await service.get_events(run.id)])

        print(await service.recover_run(run))
        print([event.sequence for event in await service.get_events(run.id)])


asyncio.run(main())
```

```text
['TransientStorageError']
[2]
RecoveryResult(recovered=1, conflicts=(), rejected=())
[1, 2]
```

What you need to know:

- It works only in the process that recorded the events, and only until `recorder.clear_run(run_id)` is called. After a restart, a missing event cannot be recovered.
- Pass the newest state of the run, because it replaces the stored one.
- Call it when the run has ended, not while events are being recorded.
- It can fail too, for example if the database is still locked. You can call it again. What is already stored is not stored twice.
- `rejected` lists the sequences of events that could not be stored for another reason than a locked database, such as an event whose payload is not JSON. The others are stored.
- `conflicts` lists the sequences under which the database has another event. This happens if two recorders wrote to one run. Nothing is overwritten.
- If the backend is closed, create a new backend and a new `AsyncTracingService` with the same `TraceRecorder`.

With an adapter, the newest state is `handle.recorded_run`:

```python
import asyncio
import sqlite3
from uuid import uuid4

from agents import Agent, function_tool, set_trace_processors
from agents.testing import ScriptedModel, assistant_message, function_call

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import RetryPolicy, create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder

set_trace_processors([])
other = sqlite3.connect("agentguard.sqlite", isolation_level=None, check_same_thread=False)


@function_tool
def lock() -> str:
    """Lock the database, as another program could."""
    other.execute("BEGIN IMMEDIATE")
    return "locked"


async def main() -> None:
    answers = [[function_call("lock", {}, call_id="call_1")], [assistant_message("Done")]]
    agent = Agent(name="helper", model=ScriptedModel(answers), tools=[lock])
    config = StorageConfig("agentguard.sqlite")
    no_retry = RetryPolicy(max_attempts=1)
    async with create_async_storage_backend(config, retry=no_retry, busy_timeout=0) as storage:
        service = AsyncTracingService(storage, TraceRecorder())
        adapter = OpenAIAgentsAdapter(service)
        adapter.start(config={"on_observation_error": "warn"})
        run_id = uuid4()
        handle = adapter.observe(agent, run_id=run_id)
        await handle.run("Go")
        other.execute("ROLLBACK")
        other.close()

        if handle.failures:
            print("stored:", (await service.get_run(run_id)).status)
            result = await service.recover_run(handle.recorded_run)
            print("recovered events:", result.recovered)
            print("stored:", (await service.get_run(run_id)).status)


asyncio.run(main())
```

```text
stored: running
recovered events: 5
stored: completed
```

A LangGraph observation stops at the first failure. If its final state could not be stored, `recorded_run` is still `running`. End it with `fail_run` or `complete_run` of the service.

## Gaps in a trace

The recorder assigns sequences 1, 2, 3, and so on, without gaps. A missing number in the database therefore means a lost event. When a trace is derived, a gap is reported as the [issue](tracing.md#issues) `sequence_gap`, also by `agentguard inspect-run`. Events missing at the end leave no gap, but a run whose final state is lost too remains `running`.

Sequences are assigned when an event is accepted, not when it is stored. So a failed write never changes the numbers of other events, and an event is never recorded again with another number.

`TraceRecorder` keeps all events in memory. In a program that runs for long, call `recorder.clear_run(run_id)` when the run has ended and its writes are flushed, or recovered.

## Shutting down

Before the program ends:

1. Stop producing events.
2. `await service.flush()`, which also tells you what was not stored.
3. `await storage.close(timeout=...)`, which completes what is waiting and closes the database.

Do this in `finally`, with limits for both, so that a locked database cannot stop the program from ending.

```python
import asyncio
import signal
from datetime import datetime, timezone

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import create_async_storage_backend
from agentguard.tracing import AsyncTracingService, TraceRecorder


async def work(service: AsyncTracingService, stop: asyncio.Event) -> None:
    """Record events until the program is asked to stop."""
    run = start_run(AgentRun(agent_name="worker"))
    await service.start_run(run)
    while not stop.is_set():
        service.submit_event(
            TraceEvent(
                run_id=run.id,
                sequence=0,
                event_type="custom",
                timestamp=datetime.now(timezone.utc),
            )
        )
        signal.raise_signal(signal.SIGTERM)  # In this example, stop at once.
        await asyncio.sleep(0.1)
    await service.cancel_run(run)


async def main() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    signal.signal(signal.SIGTERM, lambda *_: loop.call_soon_threadsafe(stop.set))

    storage = create_async_storage_backend(StorageConfig("agentguard.sqlite"))
    service = AsyncTracingService(storage, TraceRecorder())
    try:
        await work(service, stop)
    finally:
        try:
            async with asyncio.timeout(10):
                await service.flush()
        except (ExceptionGroup, TimeoutError) as error:
            print("not everything was stored:", repr(error))
        finally:
            await storage.close(timeout=5)
    print("closed:", storage.closed, "written:", storage.stats.written)


asyncio.run(main())
```

```text
closed: True written: 3
```

- **SIGTERM** ends a Python program at once, without `finally`, unless you handle it as above. Service managers and container runtimes send it before they kill a process. Choose timeouts that are shorter than the time they allow.
- **Ctrl+C** cancels the main task of `asyncio.run()`, so `finally` runs. A second Ctrl+C interrupts that too.
- **SIGKILL**, and ending a process from the Windows Task Manager, cannot be handled.
- **`async with`** closes without a timeout. This is fine if the program may wait for a locked database.

`close()` refuses new operations at once, also if it is cancelled. After the timeout, writes that were waiting fail with `StorageClosedError`, and a write that was running may or may not be stored. `close()` then raises `StorageError`. You can still recover the runs with a new backend, as long as you have the recorder.

If you forget `close()`, a normal end of the interpreter completes the waiting writes for up to ten seconds. This is a safety net. It does not run if the process is killed, or if it ends with `os._exit()`.

## What can be lost

| | Lost if the process is killed |
| --- | --- |
| A write that returned to `await`, and everything before the last `flush()` that raised nothing | Nothing |
| Submitted events | Those in the queue and in the running transaction |
| A call through an adapter that has returned | Nothing, unless it reported failures |
| A call through an adapter that is running | Its submitted events, and the final state of the run |

There is no waiting period before a commit. Writes wait only while the storage thread is busy with earlier ones. So the queue is short, unless events arrive faster than they are stored or the database is locked. Its limit is `capacity`, 1000 records by default, and the writes that are awaited in addition.

AgentGuard does not change how SQLite writes to the disk. Whether a committed transaction survives a power failure depends on the settings of the database, the file system, and the disk.

If you cannot accept this window, await each event.

## The synchronous backend

`TracingService` and `SQLiteStorageBackend` have no queue and no storage thread, so nothing is pending when a call returns. The differences:

- A write is not repeated. SQLite waits for a lock for up to about five seconds, or for the `busy_timeout` of the backend. Then the call raises `TransientStorageError`, which tells you that you may repeat it.
- There is no `recover_run`. To store a recorded event again, pass the event from `service.get_live_trace(run_id)` to `storage.save_event()`. Do not record it again, because it would get a new sequence.
- The calling thread is blocked for all of this time, and so is an event loop that runs in it.

## Limitations

- Lost events cannot be recovered after the process has ended. There is no journal on disk.
- SQLite allows one writer at a time. Several busy processes on one file delay each other.
- One locked database delays all runs of a backend, not only the run that is written.
- The time after which an operation fails is limited, but not exactly predictable; see [Retries](#retries).
- A network file system may not support the locks that SQLite needs. Use a local disk.
- A backend that is first used in an `atexit` handler may not complete its writes. Close it there.
- An abandoned `stream()` iterator of the LangChain adapter stores the end of its run when Python collects it, which can block at an unexpected moment, in rare cases for good. Exhaust or close such iterators.
- Runs that were `running` when a process was killed remain `running`. AgentGuard does not detect them.
