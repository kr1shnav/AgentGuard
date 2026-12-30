# Async Storage Architecture

Status: implemented. See the guides on [use](async-persistence.md), [reliability](reliability.md), and [performance](performance.md).

## Problem

`SQLiteStorageBackend` writes each event in its own transaction, in the calling thread. In an async application that is the thread of the event loop, so every agent waits for each commit. A committed transaction on a disk also takes milliseconds, whatever thread runs it, which limits a process to one or two hundred events per second on the machine used for the measurements below.

Moving writes to another thread solves the first problem only. The second needs several events per transaction.

## Decision: one worker thread that commits in groups

`AsyncSQLiteStorageBackend` owns one worker thread. All operations are jobs in one queue, which the thread processes in order. Adjacent writes that are waiting when the thread becomes free are committed together, up to a limit.

```mermaid
flowchart LR
    A[async callers] -->|await| Q[bounded queue]
    C[sync callbacks] -->|submit| Q
    Q --> W[worker thread]
    W -->|one transaction per group| D[(SQLite)]
    W -->|result of each job| A
```

- **Values are taken at submission.** A run or payload that is changed afterwards is stored as it was, and content that cannot be stored fails at once.
- **No timer.** A group is what arrived while the previous commit ran. A lone event is written at once, and groups grow with the load.
- **Awaiting means stored.** `await save_event(event)` returns after the transaction containing the event was committed. Batching does not weaken this.
- **Ordered.** Jobs run in the order of submission. A read sees all writes submitted before it.

The thread uses the existing `SQLiteStorageBackend`, so there is one schema, one set of statements, and one mapping of errors. The database files are the same, and both backends can use one file.

### Why not `aiosqlite`

SQLite has no asynchronous interface. `aiosqlite` also runs the standard `sqlite3` module in a thread per connection. Using it through SQLAlchemy needs two more dependencies (`aiosqlite` and `greenlet`) and a second implementation of every operation. A prototype comparison with 600 events in a file, in events per second:

| Variant | 1 producer | 50 producers |
| --- | ---: | ---: |
| `SQLiteStorageBackend` in the event loop | 164 | 132 |
| The same in a one-thread executor | 146 | 134 |
| `aiosqlite` 0.22 | 51 | 130 |
| SQLAlchemy asyncio with `aiosqlite`, one connection | 91 | 83 |
| `aiosqlite` with groups built on top | 119 | 1137 |
| Worker thread with groups | 124 | 1036 |

The numbers are from a prototype; those of the implementation are in [Performance](performance.md). The disk was noisy, so differences below a factor of two mean nothing. The gain comes from the groups, not from the driver, and a single producer that awaits each event gains no throughput from any variant. `aiosqlite` also leaves a transaction open if it is cancelled between two statements, and an unclosed connection prevents the interpreter from exiting.

A driver for a server database such as PostgreSQL is genuinely asynchronous. It can implement `AsyncStorageBackend` directly, without a worker thread. The protocol therefore does not mention threads, and the core has no dependency on a driver.

## Interfaces

| Type | Role |
| --- | --- |
| `AsyncStorageBackend` | Protocol with the operations of `StorageBackend` as coroutines, and `save_events`, `flush`, and `close` |
| `AsyncQueryableStorage` | Optional extension: `query_runs` and `iter_events` |
| `WriteBehindStorage` | Optional extension: `submit_run` and `submit_event`, which can be called from any thread and return a `concurrent.futures.Future` |
| `AsyncSQLiteStorageBackend` | Implements all three |
| `AsyncTracingService` | `TracingService` with coroutines |
| `RetryPolicy` | Bounded attempts with exponential backoff, for transient failures |

`StorageBackend`, `SQLiteStorageBackend`, and `TracingService` keep their interfaces and behaviour.

## Lifecycle

The constructor does no input or output. The database is opened by `async with`, `open()`, or the first operation. `close()` refuses new operations, completes the waiting ones, and then closes the database. Closing cannot be undone: if `close()` is cancelled, the worker still finishes. With a timeout, waiting operations fail when it expires; the one that is running cannot be stopped, and its outcome is unknown. Closing twice, also from another loop, is allowed. Operations on a closed backend raise `StorageClosedError`.

If a program ends without `close()`, waiting writes are completed at interpreter exit for a limited time, and what remains is logged as an error. This is a safety net, not a replacement for `close()`.

If opening fails, the operation fails and the next one tries again. The backend is not bound to an event loop. It cannot be used in a forked child process, which has no worker, and raises an error there.

## Transactions and failures

Every job is atomic. `save_events` stores all of its events or none.

If a group fails because the database is locked, the whole group is rolled back and repeated. Trying its jobs one by one would wait for the lock once per job. If a group fails for another reason, it is rolled back and written again with a savepoint around each job. An invalid job then fails alone and with its own error, and the others are stored. A failure of the transaction as a whole, such as a full disk, fails all of them.

| Error | Meaning |
| --- | --- |
| `TransientStorageError` | The database was busy or locked. Repeated according to the retry policy, then raised |
| `StorageNotFoundError` | The run is not stored. Not repeated |
| `StorageError` | Any other failure, such as a duplicate or a full disk. Not repeated |
| `StorageQueueFullError` | See [Backpressure](#backpressure) |
| `StorageClosedError` | The backend is closed |

A failed attempt is rolled back before it is repeated, so a repetition cannot store an event twice. The primary key and `UNIQUE(run_id, sequence)` also exclude it. An event submitted twice is stored once, and the second submission fails.

The number of attempts, the delays, and the time for which SQLite itself waits for a lock are all bounded, and so is the time after which an operation fails.

Every failed write is counted and logged with the type of the error and the ID of the record, but without content. So a failure is visible even if nobody awaits the result.

While the worker waits for a repetition, later jobs wait too. Otherwise an event could be stored before its run.

## Backpressure

A coroutine that awaits a write is its own backpressure: it cannot produce the next event before this one is stored. Submitted events need a limit. The queue has a capacity, counted in runs and events, and when it is reached `submit_event`

- blocks the calling thread by default. The worker needs neither the caller nor an event loop to make space, so this cannot deadlock. In a callback on the event loop it blocks the loop, as every write does with the synchronous backend;
- or, with `overflow="raise"`, raises `StorageQueueFullError`, and the event is not stored.

Events are never dropped silently, and there is no policy that discards queued events. Submitting runs does not raise when the queue is full, because a run without its final state is worse than a delay.

A callback of a returned future runs in the worker. Submitting from there never blocks; if the queue is full, it raises.

## Cancellation

- Cancelling `await storage.save_event(event)` withdraws the job if it has not started. If it has, the job completes. The event is stored completely or not at all, but a cancelled caller cannot tell which.
- Cancelling `await service.record_event(event)` does not withdraw it. The recorder has already assigned the sequence, and withdrawing would leave a gap. The write continues, unless its event loop ends, and a failure is reported by `AsyncTracingService.flush()`.

## Tracing

`AsyncTracingService` accepts an event in the recorder and awaits its storage. Sequences are assigned by the same `TraceRecorder`, in the order of acceptance and without an `await` in between.

Framework callbacks are partly synchronous, and called in the loop or in other threads. Adapters therefore cannot await each event. When an adapter is given an `AsyncTracingService`, it submits events and continues, and awaits the outstanding writes of its run at two points:

1. after the start of the run, before anything is executed, so that an unusable database is still noticed first;
2. at the end of the run, before the result is returned. The events are awaited before the final state of the run is written, because it contains the number of failures.

If the task is cancelled at one of these points, the remaining writes of the run are completed first, blocking the loop. Otherwise the stored run would stay in the state `running`.

The LangGraph adapter reads the stream itself, and stops at the first failure to store an item. It therefore also waits after each item.

No lock is held while waiting. Pending writes and failures are tracked for each run, so one run never receives the failures of another.

When the call returns, the run is stored, or the failures are in `handle.failures` and are raised as before. Synchronous entry points of an adapter block at these points instead.

## Durability

Events which were awaited are in the database. Events which were submitted but not yet committed exist in memory only, and are lost if the process is killed. This is at most the capacity of the queue, and usually the events of the last few milliseconds.

A durable outbox was considered and rejected: it would be another file with one commit per event, which is exactly the cost of writing the event to the database. An application that cannot accept the window awaits each event, or uses the synchronous backend.

Delivery is therefore not exactly-once. An event is stored at most once, and each failure to store it is reported unless the process dies.

If writes failed although the process survived, for example because the database was locked for long, the recorder still has the events. `AsyncTracingService.recover_run` waits for pending writes of the run, compares the recorded events with the stored ones by sequence and ID, and stores those which are missing. A sequence that is stored with another ID is reported as a conflict. An event that cannot be stored is reported too, and does not prevent the others from being stored.

## Alternatives not chosen

- **`asyncio.to_thread` for each call**: uses the shared pool of the application, has no order between calls, and commits each event separately.
- **A queue with a flush interval**: adds latency and a value to tune, without a gain in the [measurements](performance.md#why-there-is-no-flush-interval).
- **A second connection for reads**: would let long reads run beside writes, but a read could miss writes submitted before it. Long histories are read in batches instead.
- **Several writer connections**: SQLite allows one writer at a time.
- **Switching databases to WAL**: makes commits cheaper, but changes the file for all of its users. It remains the decision of the user.
