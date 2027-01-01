# Tracing and Storage Overview

## Purpose

AgentGuard captures framework-neutral execution events, assigns deterministic per-run sequence numbers, and persists execution history for later inspection. The current implementation is intentionally small: the framework-independent adapter contracts and the LangGraph, LangChain, and OpenAI Agents SDK adapters are implemented, while additional framework adapters remain planned. The dispatcher, recorder, synchronous and asynchronous tracing services and SQLite backends, storage configuration, and inspection CLI are implemented.

## Component architecture

```mermaid
flowchart TD
    F[Framework execution] --> A[Integration adapter / mapper]
    A --> D[EventDispatcher]
    D --> S[TracingService]
    S --> R[TraceRecorder]
    S --> L[Core lifecycle functions]
    S --> B[StorageBackend]
    B --> DB[(SQLiteStorageBackend)]
    DB --> H[Persisted run and event history]
    H --> C[CLI inspection commands]
```

The core domain models, lifecycle functions, recorder, dispatcher, and storage protocol do not depend on a framework. `TracingService` is the application boundary that coordinates in-memory acceptance and durable persistence. `SQLiteStorageBackend` is selected through the storage factory and is not required by the recorder or dispatcher. `AsyncTracingService` and `AsyncSQLiteStorageBackend` take the same places in an [asynchronous application](async-persistence.md).

## Implemented and planned scope

| Capability | Status |
| --- | --- |
| Normalized `TraceEvent` model and standard event taxonomy | Implemented |
| Synchronous and asynchronous event dispatch | Implemented |
| Per-run recorder sequences and in-memory traces | Implemented |
| `TracingService` lifecycle, recording, and retrieval coordination | Implemented |
| Storage protocol and storage-specific exceptions | Implemented |
| SQLite persistence for runs and events | Implemented |
| Environment-aware storage configuration and factory | Implemented |
| CLI run and trace inspection | Implemented |
| [Spans, failures](tracing.md), and [metrics](metrics.md) derived from events | Implemented |
| [Run queries](querying.md) and batched reading of events | Implemented |
| [Export](export.md) as JSON and JSON Lines | Implemented |
| [Asynchronous persistence](async-persistence.md): storage protocols, SQLite backend, and tracing service | Implemented |
| [Bounded retries and recovery of a run](reliability.md) within the process | Implemented for asynchronous persistence |
| LangGraph adapter and framework-specific event normalizer | Implemented for verified LangGraph 0.6.11 |
| [LangChain adapter](integrations/langchain.md) and event normalizer | Implemented for `langchain-core>=1.7.5,<2.0` |
| [OpenAI Agents SDK adapter](integrations/openai-agents.md) and event normalizer | Implemented for `openai-agents>=0.28,<0.31` |
| Additional framework adapters and mappers | Planned |
| PostgreSQL or other server backend | Planned |
| Journal that survives the process, and exactly-once semantics | Not implemented; see [what can be lost](reliability.md#what-can-be-lost) |
| Dashboard and retention | Planned |

## Run lifecycle

1. A caller or adapter creates a validated `AgentRun`.
2. `TracingService.start_run()` persists the run through `StorageBackend`.
3. Normalized events are submitted to `TracingService.record_event()` directly or through an explicitly registered dispatcher handler.
4. A lifecycle operation (`complete_run`, `fail_run`, `cancel_run`, or `timeout_run`) applies the existing core transition function and persists the replacement run.
5. Stored history can be retrieved through `get_run()`, `get_events()`, and `get_trace()`.

Lifecycle validation remains in the core functions. Storage persists the resulting state and does not infer lifecycle transitions from event names.

## Event recording and persistence

The event path is:

```text
normalized TraceEvent
        -> EventDispatcher (optional routing)
        -> TracingService.record_event()
        -> TraceRecorder.record()
        -> sequenced TraceEvent
        -> StorageBackend.save_event()
```

`TraceRecorder` is the only component that assigns event sequences. It allocates the next sequence per run under its concurrency lock and returns a validated replacement event. The service persists that exact replacement; storage never renumbers or reorders it. SQLite returns events ordered by their stored sequence.

The recorder accepts an event before the storage write. If persistence fails, the exception is surfaced and the in-memory recorder may contain an event that is not durable. Neither service re-records, renumbers, or claims exactly-once delivery. Duplicate IDs and `(run_id, sequence)` conflicts are reported by storage.

The asynchronous backend repeats a write while the database is locked, a limited number of times. `AsyncTracingService.recover_run()` stores the recorded events of a run that are missing in the database. `TracingService` does neither. See [Reliability](reliability.md).

## Configuration and database behavior

`StorageConfig` accepts a SQLite path or URL. Configuration precedence is:

1. An explicit `StorageConfig(database_url=...)` value.
2. `AGENTGUARD_DATABASE_URL` when the configuration is initialized.
3. The default file `~/.agentguard/agentguard.sqlite`.

`StorageConfig.in_memory()` provides an explicit isolated SQLite in-memory configuration. Unsupported schemes, malformed SQLite URLs, and blank values are rejected rather than replaced with another database. `create_storage_backend()` constructs a per-instance `SQLiteStorageBackend`; callers own its lifecycle and must close it when finished. `create_async_storage_backend()` does the same for `AsyncSQLiteStorageBackend`. The CLI creates and closes a backend for each invocation using the same configuration rules.

The current SQLite schema persists runs and events, enforces the event-to-run relationship, preserves UUIDs, timestamps, payloads, event types, and recorder sequences, and uses transactional writes. It is suitable for local SDK and CLI use; it is not the final shared or high-concurrency deployment backend.

## CLI inspection

The CLI reads persisted history without reconstructing it from framework state:

```text
agentguard --database-url sqlite:///./agentguard.sqlite list-runs
agentguard --database-url sqlite:///./agentguard.sqlite show-run RUN_ID
agentguard --database-url sqlite:///./agentguard.sqlite show-trace RUN_ID
```

`list-runs` also [filters and sorts](querying.md). `inspect-run`, `metrics`, and `export` show what is derived from the events; see [tracing](tracing.md), [metrics](metrics.md), and [export](export.md). The [CLI reference](cli.md) describes all commands.

The same commands can use `AGENTGUARD_DATABASE_URL`. Empty databases and empty traces are reported clearly. A missing database is named in a note and not created. Unknown run IDs return a user-facing error and a non-zero exit code; unexpected storage failures retain diagnostic context without exposing an ordinary traceback as the command's normal output.

## Current limitations

- LangGraph, LangChain, and OpenAI Agents SDK adapters are available; integrations for other frameworks are not included yet.
- The recorder and storage write are separate operations; a process crash or storage failure can create temporary divergence.
- There is no outbox and no exactly-once guarantee. Automatic retries and recovery exist for asynchronous persistence only, and recovery needs the process that recorded the events.
- SQLite persists runs and events only. Spans and figures are derived when a run is read, so queries cannot filter by them.
- The CLI is an inspection surface, not a dashboard or execution controller.

## Future extension points

Future work can add adapters using public framework APIs, PostgreSQL, migrations, an OpenTelemetry export, and dashboard views. These extensions should preserve the current boundaries: recorder sequence ownership, framework-independent domain models, protocol-based storage, explicit resource lifecycle, and no private framework API or monkey-patching in core.
