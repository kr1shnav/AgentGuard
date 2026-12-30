# Storage Architecture

## Purpose and scope

Storage is the durable boundary for AgentGuard execution history. It persists validated AgentGuard domain data produced by the core and `TraceRecorder`, then makes that history available to the CLI, dashboard, tests, and future reporting features. Storage is not responsible for observing frameworks, normalizing events, assigning recorder sequence numbers, or enforcing execution lifecycle transitions.

This document defines the persistent storage architecture and the boundary implemented by the initial SQLite backend. That backend also implements [run queries](querying.md) and reading events in batches. A second one, `AsyncSQLiteStorageBackend`, uses the same database [without blocking an event loop](async-persistence.md). Additional backends and migrations remain future work.

```mermaid
flowchart LR
    F[Framework] --> A[Integration adapter]
    A --> N[Event mapper / normalizer]
    N --> D[Event dispatcher]
    D --> T[TracingService]
    T --> R[TraceRecorder]
    T --> W[Storage boundary]
    W --> DB[(Persistent backend)]
    W --> Q[Queries / history reads]
    Q --> C[CLI / dashboard / tests]
```

The dependency direction remains one-way: framework integrations produce normalized domain data; storage consumes that data and exposes persistence-oriented operations. Storage must not reach back into an adapter or reconstruct execution by inspecting framework objects.

## Storage responsibilities

The storage layer owns:

- Persisting `AgentRun` records and their lifecycle fields.
- Persisting `Trace`, `TraceEvent`, `TraceStep`, and `ToolCall` data in a form that preserves their relationships.
- Appending or saving recorder-produced events without changing their `id`, `run_id`, `step_id`, `sequence`, timestamp, event type, or payload.
- Retrieving complete or filtered execution history by stable AgentGuard identifiers.
- Maintaining referential integrity and detecting storage-level conflicts or corruption.
- Defining transaction boundaries for groups of related writes.
- Translating backend failures into storage-specific errors at the storage boundary.
- Answering queries for runs, such as by status, time range, failures, and tool. Filtering by arbitrary event types and regression-oriented selection are future work.

The current SQLite backend implements the run and event portions of this boundary. Step and tool-call persistence remain part of the forward-compatible storage design and are not represented by SQLite tables yet.

The storage layer does not own:

- Domain validation or lifecycle transitions; those remain in the core models and lifecycle functions.
- Event-type mapping, framework capture, or adapter dependency handling.
- Event routing; `EventDispatcher` delivers events to consumers.
- Recorder ordering; `TraceRecorder` assigns per-run sequence numbers and creates in-memory history.
- Presentation, formatting, dashboard state, or CLI-specific filtering policy.

The initial persistence path should save the `AgentRun` and its associated records after domain validation, and append normalized events as they are accepted. An implementation may batch writes, as the asynchronous backend does, but batching must not alter event identity or recorder acceptance order.

## Architectural boundaries

Storage APIs accept AgentGuard domain models or small persistence-neutral query values. They must not accept framework-specific callback objects, LangGraph nodes, provider response objects, or private framework state. The core remains free of SQLite, SQLAlchemy, PostgreSQL, and framework imports; backend dependencies belong behind the storage package boundary.

The dispatcher and recorder may be used without storage. In-memory tracing therefore remains useful for tests and short-lived inspection. A storage consumer can subscribe to dispatched events or persist recorder snapshots, but it must not become the owner of sequence assignment. Storage is downstream of the recorder and is replaceable without changing integrations or core domain models.

## Storage interface

The implemented `StorageBackend` protocol is deliberately small. Backend-specific classes remain behind the protocol, and callers exchange AgentGuard domain models rather than framework objects.

Essential operations:

| Operation | Purpose |
| --- | --- |
| Save or upsert run | Persist an `AgentRun` and its current lifecycle state. The implementation must define whether repeated saves are idempotent by `AgentRun.id`. |
| Append event | Persist one recorder-produced `TraceEvent`, preserving its identity and sequence. Duplicate handling must be explicit and must not silently renumber an event. |
| Get run | Retrieve an `AgentRun` by ID, or report that it does not exist. |
| Get events | Retrieve a run's events in recorder sequence order. |
| Get trace | Retrieve a complete `Trace` projection for a run, including recorded steps and events where available. |
| List run IDs | Support history discovery. |
| Clear/delete history | Remove one run's related records under a defined transaction, or provide an explicit retention/deletion operation. |

`Save trace` can be useful as a convenience for importing a complete recorder snapshot, but it should delegate to the same run/event/step persistence rules rather than create a second consistency path. Step and tool-call save operations become essential when the recorder begins producing those records; they need not be separate public operations if a validated trace write is the chosen boundary.

### Optional extension: `QueryableStorage`

`QueryableStorage` extends `StorageBackend` with two methods. It is separate, so that a backend without them remains valid; callers check with `isinstance`.

| Method | Purpose |
| --- | --- |
| `query_runs(RunQuery) -> RunPage` | Filter, sort, and page runs. The page and the total come from one state |
| `iter_events(run_id, after_sequence=-1, batch_size=500)` | Read a run's events in batches, without a lock in between |

`SQLiteStorageBackend` implements both on the existing columns and JSON values. When it opens a database, it creates two indexes, on the start time of runs and on the run IDs of failed events, if that is possible without waiting. A read-only database, or one being written to, is used without them. Tables and columns are unchanged, so earlier versions can still use the database. The semantics and measurements are in [Finding runs](querying.md).

### Asynchronous protocols

`AsyncStorageBackend` has the operations of `StorageBackend` as coroutines, and `save_events`, `flush`, and `close`. `AsyncQueryableStorage` and `WriteBehindStorage` are its optional extensions. `StorageBackend` is unchanged. The [design](async-storage-architecture.md#interfaces) and a [guide for own backends](async-persistence.md#writing-your-own-backend) are in separate documents.

Retention policies should be implemented behind this small interface. A generic query language, unit-of-work framework, or repository hierarchy is not required for the initial backend.

## Data ownership and relationships

The domain model is the source of meaning; storage is the durable representation. A conceptual relational layout is:

```text
AgentRun (id)
  └── Trace / execution history (run_id)
        ├── TraceEvent (id, run_id, optional step_id, sequence)
        └── TraceStep (id, trace_id, optional parent_step_id)
              └── ToolCall (id, step_id)
```

The current models use these relationships explicitly: `TraceEvent.run_id` links an event to a run, `TraceEvent.step_id` optionally links it to a step, `TraceStep.trace_id` links a step to a trace, and `ToolCall.step_id` links a tool call to a step. Storage must preserve optional relationships rather than inventing missing `AgentRun`, `TraceStep`, or tool records. The current recorder returns a `Trace` with an empty `steps` collection when no steps have been recorded; persistence should preserve that meaning.

Events are ordered by `sequence` within a run. The stored event identity is `TraceEvent.id`; the source framework identifier, when available, remains payload metadata for future deduplication policy. A backend may enforce uniqueness for `(run_id, sequence)` and `id`, provided conflict handling is explicit and does not rewrite accepted events.

## Concurrency and transaction strategy

The recorder is the authority for deterministic acceptance order. Storage must use the sequence already assigned by the recorder and must not derive ordering from database insertion time or timestamps. Concurrent producers should be serialized at the recorder boundary; concurrent storage consumers must use transactions and appropriate locking or unique constraints so an event is not partially written or silently duplicated.

For an initial SQLite backend:

1. Validate domain objects before persistence.
2. Write a run and its related records in a transaction when a complete snapshot is saved.
3. Append an event in its own short transaction when events are persisted incrementally.
4. Commit only after all rows and relationship checks for that operation succeed.
5. Roll back the complete operation on failure and surface a storage error with the run/event context.

An event accepted by the recorder but rejected by storage must remain observable as a storage failure; it must not be silently discarded or assigned a new sequence. Retries must be idempotent by event identity. The asynchronous backend [repeats](reliability.md#retries) only a transaction that was rolled back; the synchronous one does not retry. Storage I/O has a synchronous and an asynchronous path. An application that must not block its event loop uses the asynchronous one.

Snapshot reads should return newly materialized domain objects or immutable/read-only results, not mutable references to a storage session or internal cache. A complete trace read should be coherent with its transaction isolation level: it must not combine a run from one state with events from an incompatible partial write.

## Serialization and schema evolution

Persistence serialization must round-trip the validated domain fields:

- UUIDs use a stable canonical representation.
- Timezone-aware datetimes retain their offset or are normalized by an explicit, documented UTC policy.
- `RunStatus`, `StepStatus`, `StepType`, `ToolCallStatus`, and `EventType` values serialize using their string values.
- `TraceEvent.event_type` remains an unrestricted string so custom event types remain compatible.
- Payload, metadata, tool input, and tool output retain JSON-compatible structure without provider-specific columns in the core schema.
- Optional IDs and timestamps remain nullable where the domain model permits them.

The storage schema should be versioned independently from application releases and changed through explicit migrations. Migrations must preserve existing event IDs, run IDs, sequence values, timestamps, and payloads. New payload fields should generally be additive. If a future model change needs a column transformation, the migration must provide a backward-compatible read or a clear upgrade boundary rather than silently dropping unknown metadata.

## Storage error handling

Validation errors should be raised before a write reaches the backend. Backend connectivity, constraint, serialization, transaction, and migration failures should be translated into narrowly scoped storage errors while retaining the original exception as its cause and including the relevant run or event ID. A missing run should be distinguishable from a backend outage. Deletes and clears should report their transaction outcome and must not leave relationships partially removed.

The existing `TraceNotFoundError` is appropriate for a domain-level request for a trace with no known history. Storage-specific errors are subclasses of `StorageError`. `TransientStorageError` marks a failure that may not occur again, because the database was busy or locked; see [Reliability](reliability.md#failures).

## Backend comparison

| Backend | Development complexity | Local usability | Concurrency | Persistence | Deployment and scale |
| --- | --- | --- | --- | --- | --- |
| SQLite | Low; fits the existing SQLAlchemy boundary and needs no server. | Excellent; one local file and simple setup. | Good for local and moderate write workloads with transaction discipline; single-writer constraints require care. | Durable local persistence. | Excellent for SDK/CLI and single-node deployments; limited for many distributed writers. |
| PostgreSQL | Higher; requires server configuration, operational setup, and deployment credentials. | Moderate to poor for a zero-setup SDK. | Strong transactional concurrency and multi-writer behavior. | Durable service-managed persistence. | Best for shared deployments, teams, and future high-volume querying. |
| JSON/file-based | Very low initially, but consistency and indexing logic become application work. | Excellent for inspection and simple export. | Weak for concurrent writers without substantial locking and atomic-file design. | Durable but vulnerable to partial writes and large-file costs. | Poor for multi-user and query-heavy deployments; useful as an export format. |
| In-memory | Minimal; already provided by `TraceRecorder`. | Excellent for tests and ephemeral runs. | Safe only within the recorder instance; no process-level durability. | None across process restarts. | Not suitable as persistent storage; useful as a test double and capture buffer. |

## Recommended initial backend

Use SQLite as the first persistent backend, behind the storage boundary and using the existing SQLAlchemy dependency. It provides durable local history, transactional integrity, relational constraints for run/event relationships, and useful querying without requiring a server. It also matches AgentGuard's SDK and CLI orientation.

SQLite is not a claim that it is the final deployment backend. The interface must keep PostgreSQL viable for shared or higher-concurrency deployments. Backend-specific SQL, connection setup, and migration details must stay in the storage implementation so adopting PostgreSQL later does not change adapters, the dispatcher, the recorder, or the core domain models.

## Storage configuration

The centralized `StorageConfig` model provides the SQLite location without coupling callers to a backend constructor. Configuration resolution uses an explicit `database_url` or path first, then `AGENTGUARD_DATABASE_URL`, and finally the default path `~/.agentguard/agentguard.sqlite`. Unsupported URL schemes and malformed SQLite URLs are rejected during configuration; there is no silent fallback after an invalid value.

`StorageConfig.in_memory()` is the explicit in-memory option for tests and development. The `create_storage_backend` factory accepts a `StorageConfig` and returns an independently managed `SQLiteStorageBackend`; it does not own global engines, sessions, or `TracingService` state. Callers remain responsible for closing the returned backend or using its context manager. `create_async_storage_backend` does the same for `AsyncSQLiteStorageBackend`. The CLI uses the same configuration. PostgreSQL is not supported.

## Future extension strategy

The initial storage implementation should start with one SQLite-backed adapter and focused tests for round trips, ordering, relationships, transactions, missing records, serialization, and failure translation. A PostgreSQL adapter can later implement the same conceptual interface with backend-appropriate connection pooling and transaction settings. JSON [export](export.md) is implemented in the observability package as a portability feature, not as a store; importing an export into a database is not.

Future extensions may add queries by event type and regression-test identifiers; retention and archival; event deduplication; and read replicas. These additions must preserve the existing domain contracts and avoid making presentation consumers depend on backend-specific models. No extension should move framework knowledge or lifecycle logic into storage.
