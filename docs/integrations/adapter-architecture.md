# Framework Adapter Architecture

Status: architecture and implementation reference. The framework-independent contracts and the LangGraph, LangChain, and OpenAI Agents SDK adapters are implemented; additional adapters remain planned.

## Goals and boundaries

Adapters make framework execution observable without making AgentGuard depend on a framework. The existing boundary is authoritative: adapters produce `TraceEvent` values, `TracingService.record_event()` accepts them, and `TraceRecorder` assigns the final per-run sequence before persistence.

```mermaid
flowchart LR
 F[Framework runtime] --> O[Adapter observer]
 O --> N[Framework normalizer]
 N --> E[TraceEvent]
 E --> D[EventDispatcher]
 D --> S[TracingService]
 S --> R[TraceRecorder: assigns sequence]
 S --> P[StorageBackend]
```

Framework imports, callback registration, event-shape handling, and version checks belong in an optional adapter package. Core must not import LangGraph, LangChain, OpenAI Agents SDK, CrewAI, or provider SDKs. Adapters do not own persistence, lifecycle rules, assertions, retries, or reporting.

## Existing implementation relied on

`TraceEvent` is a frozen record with AgentGuard UUID `id`, `run_id`, optional `step_id`, recorder-filled `sequence`, string `event_type`, timezone-aware `timestamp`, and copied `payload`. The existing `EventType` vocabulary covers run, LLM, tool, step, agent-message, and custom events.

`EventDispatcher` routes already-normalized events to handlers and supports sync/async dispatch. `TracingService.record_event()` calls `TraceRecorder.record()` first, then persists the exact returned event. `TraceRecorder` owns sequence assignment under its lock; adapters must never calculate, copy, or repair the final sequence. Storage does not renumber events. The base package has no required framework dependency; LangGraph and LangChain remain optional.

## Adapter responsibilities

An adapter validates its optional dependency and compatibility range, attaches through a documented public mechanism, creates a run context, maps source IDs to AgentGuard IDs, extracts available identity/timestamps/parents/inputs/outputs/errors/metadata, normalizes signals, forwards events to `TracingService` (directly or via `EventDispatcher`), and closes subscriptions on completion, failure, cancellation, or context-manager exit.

Framework-specific logic stays at this edge. Adapters are observational and must not change agent results or control flow. Agent failures become domain failure events; instrumentation failures remain distinguishable.

## Common contract

The framework-independent contract is implemented in `agentguard.integrations.protocols`:

```python
from collections.abc import Mapping
from typing import Any, Protocol
from uuid import UUID


class Adapter(Protocol):
    @property
    def framework_name(self) -> str: ...
    @property
    def framework_version(self) -> str: ...
    @property
    def supported_capabilities(self) -> frozenset[str]: ...
    def start(self, *, config: Mapping[str, Any] | None = None) -> None: ...
    def observe(self, execution: Any, *, run_id: UUID | None = None) -> "ObservationHandle": ...
    def close(self) -> None: ...


class ObservationHandle(Protocol):
    def close(self) -> None: ...
```

`execution` is framework-specific only at the integration edge. Sync/async variants may be added where required. Mandatory capabilities are framework identity/version compatibility, top-level observation, normalization of supported signals, run outcomes, and resource release. Optional capabilities include LLM tokens, tool/node lifecycle, nested graphs, custom events, cancellation, retries/attempts, and resume identity. Unsupported capabilities must be reported, not fabricated.

## Event normalization

Each event receives a new AgentGuard event UUID. Source IDs remain under namespaced `payload["source"]` (`framework`, `execution_id`, `event_id`, `kind`, `attempt`) and are not assumed globally unique. Stable run/step IDs are reused for correlated source events; missing IDs are recorded as missing rather than invented.

| Activity | Event | Required relationship/payload |
| --- | --- | --- |
| Execution starts/ends/fails | `run_started`, `run_completed`, `run_failed` | `run_id`; input/output/error and source metadata. |
| Model invocation | `llm_started`, `llm_completed`, `llm_failed` | optional `step_id`; model/provider/usage/request/response/error. |
| Tool invocation | `tool_started`, `tool_completed`, `tool_failed` | source tool-call ID, name, input/output/error, parent. |
| Node/task/step | `step_started`, `step_completed`, `step_failed` | stable step ID, name/type, parent context. |
| Agent/message update | `agent_message` | role/content shape and source metadata. |
| Framework-specific signal | `custom` | source kind, original metadata, and `unsupported: true` when applicable. |

`timestamp` is the timezone-aware source timestamp or a documented fallback. `TraceRecorder`, never the adapter, assigns `sequence` in acceptance order. Concurrent producers must use a concurrency-safe dispatch boundary; timestamps are not ordering. Nested executions retain parent execution/step metadata. Unknown events may be omitted or retained as `custom`, but may not fabricate lifecycle transitions.

## LangGraph integration design

LangGraph is the first implemented adapter and remains optional. Current public documentation describes compiled graph `.stream()`/`.astream()` and modes including `values`, `updates`, `messages`, `custom`, and `debug`; `messages` carries model chunks with metadata and `updates` exposes state updates after steps. Sources: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), [streaming](https://docs.langchain.com/langsmith/streaming), and [runtime](https://docs.langchain.com/oss/python/langchain/runtime).

The preferred approach is a wrapper around the caller's public `graph.stream()`/`graph.astream()` invocation, requesting only the modes needed by declared capabilities. It emits run lifecycle events, maps `updates` to node/step activity when the documented shape is sufficient, maps `messages` to LLM/message events, and maps `custom` to custom events. `debug` is opt-in diagnostics, not a required schema. The adapter must verify concrete stream shapes at runtime and preserve raw source data when fields are unavailable.

If LangChain runnables/models/tools are used inside the graph, the separate [LangChain adapter](langchain.md) can observe the compiled graph through their documented callbacks for finer LLM/tool events. That is optional and cannot be assumed for arbitrary Python nodes. No private Pregel state, monkey-patching, or undocumented callback fields may be used.

Parallel nodes and subgraphs retain source namespace, node name, and parent context; concurrent events are accepted in recorder order. Streaming tokens may be aggregated or emitted according to capability/configuration. Retries and checkpoint resume must retain attempt metadata. Interrupts are not automatically failures; until a stable domain event exists, they are preserved as `custom` events, or marked with `control_flow` where a framework reports them as errors.

## Optional dependencies

The base package stays lightweight. Each implemented adapter has its own extra: `agentguard[langgraph]` (`langgraph>=0.2,<1.0`), `agentguard[langchain]` (`langchain-core>=1.7.5,<2.0`), and `agentguard[openai-agents]` (`openai-agents>=0.28,<0.31`). Core imports no optional package. Each adapter's `check_optional_dependency()` reports a missing extra or unsupported version with an actionable message; the LangChain and OpenAI Agents SDK adapters also call it in `observe()`. Future `crewai` and custom integrations own their compatibility matrices.

## Reliability and errors

Framework execution errors are agent failures and normalize to failed events. Missing packages and unsupported versions are setup errors. Malformed source events are normalization errors with framework/source/execution context and must not become valid lifecycle events. Dispatcher failures are instrumentation failures; existing dispatcher aggregation is surfaced. Tracing/storage failures are instrumentation failures: `TracingService` propagates them after recorder acceptance, without a retry. `AsyncTracingService` collects those of submitted events, after the storage has repeated [transient failures](../reliability.md#retries). Neither renumbers events or guarantees exactly-once delivery.

The future default should fail fast for lifecycle events when trace integrity is required, with explicit best-effort mode for applications that prefer execution to continue. Best-effort mode records diagnostics and may mark a trace incomplete; it cannot claim durable delivery.

## Synchronous and asynchronous services

An adapter accepts a `TracingService` or an `AsyncTracingService`. Frameworks call many callbacks synchronously, so an adapter cannot await each event. With the asynchronous service it submits events, and waits at two points: before the framework is called, until the start of the run is stored, and before the result is returned, until all events and the final state are stored. The LangGraph adapter reads a stream itself, and waits after each item.

`agentguard.integrations.persistence` contains this for all adapters. An adapter writes its steps once, as a generator that yields where it has to wait. Its asynchronous methods await there, and its synchronous ones block. No lock may be held at these points. `check_service` refuses an asynchronous service whose storage does not implement `WriteBehindStorage`. Which methods block is listed in the [guide](../async-persistence.md#which-methods-block).

## Testing strategy

Use captured source fixtures for normalizer unit tests; contract tests for identity, parent links, timezone handling, custom events, and no sequence assignment; version-matrix integration tests; and failure tests for malformed events, missing dependencies, unsupported versions, cancellation, concurrency, storage failure, and agent failure. LangGraph fixtures should cover sync/async graphs, nodes, tools/models where available, subgraphs, parallel branches, streaming, interrupts, and resume.

## Roadmap

1. Expand shared contract and normalization test utilities without moving framework logic into core.
2. Evaluate and add CrewAI and custom-agent integrations separately.
3. Formalize shared capabilities or richer domain models only after repeated needs across integrations.

The abstraction stays small; framework-specific richness belongs in namespaced metadata until a core change is justified.

## LangGraph implementation status

The first adapter and its integration tests are now implemented in
`agentguard.integrations.langgraph`. The tested public API is LangGraph `0.6.11`
through the optional `langgraph>=0.2,<1.0` extra, with an explicit runtime check
for that verified version. The adapter supports direct
`stream()`/`astream()` consumption for `values`, `updates`, `messages`, `custom`,
`debug`, `checkpoints`, `tasks`, and documented multi-mode tuples. It requires a caller-provided AgentGuard run
ID, leaves sequence assignment to `TraceRecorder`, names the node of an `updates` item,
measures the duration of the run, and does not claim universal
tool lifecycle, LLM lifecycle, nested-graph parent relationships, or
`events` normalization.

## LangChain implementation status

The adapter is implemented in `agentguard.integrations.langchain` and tested with
`langchain-core` 1.7.5, 1.9.5, and 1.9.8. It observes one runnable execution through
public callbacks and records run, step, LLM, and tool lifecycles with parent
relationships and measured durations. It does not record streamed tokens, only the time
to the first one, and it reports persistence failures after
the execution instead of interrupting it. See the [user guide](langchain.md) and the
[design](langchain-design.md).

## OpenAI Agents SDK implementation status

The adapter is implemented in `agentguard.integrations.openai_agents` and tested with
`openai-agents` 0.28.0, 0.29.0, and 0.30.0. It observes one `Runner` call through
public hooks and trace processors and records run, step, LLM, and tool lifecycles with
parent relationships, including handoffs, guardrails, and nested agents. It does not
record stream events, and it reports persistence failures after the execution instead of
interrupting it. See the [user guide](openai-agents.md) and the
[design](openai-agents-design.md).
