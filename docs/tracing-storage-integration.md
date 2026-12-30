# Tracing and Storage Integration

## Purpose and current state

This document defines how AgentGuard tracing and durable storage work together. The orchestration layer described here is implemented by `TracingService`; the document records its contract and consistency boundaries without changing the existing dispatcher, recorder, storage protocol, SQLite backend, domain models, or lifecycle functions.

`AsyncTracingService` follows the same contract with coroutines. Where it differs, this document says so; see also [Asynchronous Persistence](async-persistence.md) and [Reliability](reliability.md).

The current components are intentionally separate:

- `EventDispatcher` routes a received `TraceEvent` to registered handlers in registration order. It supports synchronous dispatch and asynchronous dispatch, but does not transform events.
- `TraceRecorder` assigns the next sequence number per `run_id`, creates a validated replacement `TraceEvent`, and maintains in-memory histories protected by an `RLock`.
- `StorageBackend` is a synchronous protocol for saving runs/events and retrieving or clearing isolated snapshots. It does not assign event sequences.
- `SQLiteStorageBackend` persists runs and events transactionally in `runs` and `events` tables, enforces foreign keys, and reconstructs a `Trace` from stored events. It does not store fabricated steps.
- Core lifecycle functions return validated replacement models for run, step, and tool transitions. They do not persist those replacements.

The intended dependency direction is:

```text
framework -> adapter/normalizer -> EventDispatcher -> orchestration layer
                                                       ├── TraceRecorder
                                                       └── StorageBackend
```

## Component responsibilities

### EventDispatcher

The dispatcher is the routing boundary. It accepts a normalized event and invokes handlers registered for that event type, preserving registration order. It does not assign sequences, persist data, apply lifecycle transitions, or contain SQLite/SQLAlchemy knowledge. Handler failures are collected and raised as an `ExceptionGroup` after matching handlers have been attempted.

Because handlers receive the same input event, the dispatcher is not a transformation pipeline. In particular, a recorder handler's returned sequenced event is not automatically passed to a later handler.

### TraceRecorder

The recorder is the authority for in-memory event acceptance order. For each run it:

1. Takes a normalized input event.
2. Assigns the next sequence starting at 1 under its lock.
3. Rebuilds a validated `TraceEvent` without mutating the input.
4. Appends the replacement to that run's history.
5. Returns the recorded event.

Its `get_events`, `get_trace`, and `run_ids` methods return snapshots. It has no storage dependency and must remain usable for tests and ephemeral tracing.

### StorageBackend

The protocol is the persistence boundary. It saves `AgentRun` and recorder-produced `TraceEvent` objects, retrieves runs/events/traces, lists run IDs, and deletes or clears history. The optional extension `QueryableStorage` adds [run queries](querying.md) and batched reading of events. Implementations must preserve the event's existing `id`, `run_id`, `sequence`, timestamp, event type, and payload. They must not generate sequences or reorder events.

### SQLiteStorageBackend

The current backend is a synchronous, per-instance SQLite implementation. Each write is transactional. It stores runs and events, uses a foreign key from event to run, enforces event ID and `(run_id, sequence)` uniqueness, serializes JSON and timezone-aware timestamps explicitly, and returns newly materialized domain objects. Missing records raise `StorageNotFoundError`; database/serialization failures become `StorageError`.

### TracingService

The orchestration layer coordinates the components without making either the recorder or storage aware of the other implementation. It owns the application-level ordering between lifecycle persistence, recording, and event persistence. It should accept only AgentGuard domain types and depend on the `StorageBackend` protocol, not on SQLite or a framework.

```mermaid
flowchart TD
    F[Framework adapter / normalizer] --> D[EventDispatcher]
    D --> O[TracingService]
    O --> R[TraceRecorder]
    O --> S[StorageBackend]
    S --> DB[(SQLite today / other backend later)]
    O --> L[Core lifecycle functions]
    R --> M[In-memory Trace snapshots]
    S --> H[Durable execution history]
```

## Integration approach evaluation

### A. Optional storage inside `TraceRecorder`

This approach adds a storage dependency or optional storage callback directly to the recorder. It makes the common capture path look simple, but couples the in-memory recorder to persistence concerns and complicates its current independently testable contract. The recorder would need to decide whether an event is accepted before or after a storage write, translate storage failures, and expose retry or divergence behavior. It would also make replacing storage more invasive.

This approach is not recommended. Sequence assignment belongs in the recorder, but persistence policy does not. The current recorder should remain framework- and database-independent.

### B. Register storage as an `EventDispatcher` handler

This keeps storage optional and uses an existing extension point. However, it cannot safely persist the recorder's assigned event with the current dispatcher contract: every handler receives the original event, and handler return values are ignored. If storage runs before the recorder it stores the adapter's sequence; if it runs after the recorder it still receives that same unsequenced input. Registration order is not a data transformation chain.

It also makes failure behavior depend on unrelated handler registration. The dispatcher reports failures after attempting handlers, but it cannot atomically coordinate recorder acceptance and storage commit. This approach could be useful for independent observers or metrics, but is not the primary persistence integration.

### C. Dedicated tracing/storage orchestration layer

This layer receives the normalized event from the dispatch path, calls the recorder first, then persists the returned sequenced event through the protocol. It can persist runs and lifecycle replacements in explicit order, expose storage failures to the caller, and keep the current components narrowly scoped. A future backend can be substituted without changing adapters, dispatcher, or recorder.

This is the recommended approach. It makes the critical transformation visible:

```text
input TraceEvent -> recorder.record() -> sequenced TraceEvent -> storage.save_event()
```

The coordinator still cannot provide a cross-process transaction across an in-memory recorder and a database, so it must document and handle divergence rather than claim exactly-once delivery.

## Run and event workflows

### Run creation

1. The adapter or caller creates or supplies a validated `AgentRun`.
2. The coordinator calls `storage.save_run(run)` before accepting run events.
3. The run is now available to the recorder and storage. The recorder does not need a separate run registration because its histories are created when events are recorded.

If run persistence fails, the coordinator reports the `StorageError` and must not present the run as durably created. It may leave no recorder state because no event should have been accepted yet.

### Event recording

1. The dispatcher delivers the normalized input event to the coordinator.
2. The coordinator calls `recorder.record(event)`. This is the only sequence-assignment step.
3. The coordinator calls `storage.save_event(recorded_event)` using the returned replacement, never the original unsequenced event.
4. The coordinator returns or exposes the recorded event after persistence succeeds.

If storage fails after the recorder accepts an event, the in-memory trace contains an event that may not be durable. The failure must be surfaced; the coordinator must not silently drop the event, renumber it, or call `record()` again automatically. A retry, if later offered, must retry the same `recorded_event` object/ID and sequence. Re-recording the original input would create a new sequence and is not a valid retry.

The current SQLite backend rejects duplicate event IDs and conflicting `(run_id, sequence)` pairs. A retry therefore needs an explicit policy: inspect whether the original write committed, then either treat an identical stored event as already complete or report the conflict. `TracingService` does not retry. `AsyncTracingService.recover_run()` implements this policy: it compares the recorded events with the stored ones, stores those which are missing, and reports conflicts. The asynchronous backend also [repeats a write](reliability.md#retries) that failed because the database was locked. Such a write was rolled back, so its outcome is known.

### Run completion and failure

1. The caller applies `complete_run`, `fail_run`, `cancel_run`, or `timeout_run` to the current `AgentRun` using the existing lifecycle functions.
2. The coordinator persists the returned replacement with `storage.save_run(updated_run)`.
3. Retrieval combines the persisted run with its stored events through `storage.get_trace(run_id)`.

Run status persistence and event persistence are separate transactions under the current APIs. The coordinator must save lifecycle state only after the transition validates, and surface a failed status write rather than claiming completion. The stored event history remains intact if a final run update fails; a later retry can upsert the same `AgentRun.id`.

## Retrieval authority

For a live process, the recorder is authoritative for events accepted into the current in-memory capture, including events not yet persisted. Storage is authoritative for committed history across process boundaries and after restart. The coordinator should make this distinction explicit rather than silently merging two sources.

- Use recorder snapshots for low-latency live inspection.
- Use `StorageBackend.get_trace` for durable history and cross-process reads.
- After a successful `save_event`, the persisted event is expected to match the recorder-returned event by ID and sequence.
- When they differ because of a write failure or process interruption, report the divergence and use an explicit recovery operation, such as `AsyncTracingService.recover_run()`; do not silently choose one source.

## Failure and consistency semantics

### Storage write failures

Storage exceptions are observable to the coordinator caller. The coordinator does not swallow `StorageError` or convert it into a successful run/event result. The recorder may already contain the event; this is a known in-memory/durable divergence until the same recorded event is reconciled.

### Duplicate IDs and sequence conflicts

`TraceEvent.id` identifies the AgentGuard event. SQLite rejects duplicate IDs, and `(run_id, sequence)` is also unique. The coordinator must not generate replacement IDs or alter sequences to make a write succeed. Conflicts require inspection or an explicit caller-selected recovery policy.

### Concurrent event production

Concurrent producers may dispatch events concurrently. The recorder lock serializes acceptance and assigns unique per-run sequences. The coordinator must persist the exact returned event. SQLite writes are transactional and the backend uses an instance lock, but persistence order is not a replacement for recorder acceptance order; retrieval remains ordered by the stored sequence.

### Process crashes

There is an unavoidable crash window between recorder acceptance and the storage commit. A crash in that window can lose the in-memory event. The architecture does not promise exactly-once delivery or crash durability for an event until `save_event` succeeds. Events that were submitted to `AsyncTracingService` without waiting are in this window until they are committed. There is no outbox; the [reasons](async-storage-architecture.md#durability) are in the design of asynchronous persistence.

### Partial run persistence

A run must be saved before its events because the current backend enforces the event-to-run foreign key. If run creation fails, no event should be accepted. If a later run status update fails, prior events remain durable and the run may show its last successfully persisted state. Reads must expose that actual state rather than infer completion from event names.

### Async execution

`StorageBackend`, `SQLiteStorageBackend`, and `TracingService` are synchronous, and block an event loop from which they are called. `AsyncStorageBackend`, `AsyncSQLiteStorageBackend`, and `AsyncTracingService` do not. They are separate types, so the synchronous protocol is unchanged. All bundled adapters accept both services.

## TracingService API

The following API is implemented in `agentguard.tracing.service` and exported from `agentguard.tracing`:

```python
class TracingService:
    def start_run(self, run: AgentRun) -> None: ...
    def record_event(self, event: TraceEvent) -> TraceEvent: ...
    def complete_run(self, run: AgentRun) -> AgentRun: ...
    def fail_run(self, run: AgentRun) -> AgentRun: ...
    def cancel_run(self, run: AgentRun) -> AgentRun: ...
    def timeout_run(self, run: AgentRun) -> AgentRun: ...
    def get_live_trace(self, run_id: UUID) -> Trace: ...
    def get_trace(self, run_id: UUID) -> Trace: ...
    def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]: ...
    def get_run(self, run_id: UUID) -> AgentRun: ...
```

Behavior:

- `start_run` validates/persists the supplied run and returns no event state.
- `record_event` records first, persists the returned sequenced event, and returns that event only after both operations succeed.
- Lifecycle methods apply the existing core lifecycle function, persist the replacement run, and return the replacement. They must not reimplement transition rules.
- `get_live_trace` reads from `TraceRecorder`; `get_trace`, `get_events`, and `get_run` read from `StorageBackend`.

`AsyncTracingService` has the same methods as coroutines, except for `get_live_trace`. It adds `submit_run`, `submit_event`, `flush`, `settle`, `settle_blocking`, and `recover_run`.

Existing APIs remain unchanged: `EventDispatcher.dispatch`/`dispatch_async`, all `TraceRecorder` methods, all `StorageBackend` methods, `SQLiteStorageBackend.close`, and core lifecycle functions retain their current responsibilities and signatures.

## Testing strategy

The coordinator should be tested without a real framework and with a fake `StorageBackend`:

- Run creation persists before the first event.
- Recording returns a sequence assigned by the recorder and persists that exact event.
- Storage failure is surfaced after recorder acceptance and does not cause a second recording.
- Lifecycle transitions persist the returned run replacement and reject invalid transitions through core lifecycle functions.
- Concurrent recording has unique sequences and no silent event loss.
- Duplicate and sequence conflicts are surfaced from storage.
- Live and persisted retrieval paths are distinguishable.
- A process-crash boundary can be modeled by a fake backend that fails between calls; tests must not assert exactly-once behavior that is not guaranteed.

The existing dispatcher, recorder, and SQLite backend tests remain responsible for their local contracts. Integration tests should verify composition, not duplicate every backend or lifecycle unit test.

## Future extension points

PostgreSQL can implement the `StorageBackend` or the `AsyncStorageBackend` contract. Run queries are part of the storage boundary, and [export](export.md) and other [derived views](observability-architecture.md) read through it. Retention and dashboard reads should do the same.

None of these extensions should move sequence assignment into storage, make the recorder import SQLAlchemy, or require framework-specific objects in the core.
