# AgentGuard Integration-First Architecture

## Architecture overview

AgentGuard uses an integration-first execution capture architecture. Framework-specific adapters observe an agent runtime and translate its execution signals into a stable AgentGuard event model. The core framework receives only normalized events, so tracing, persistence, testing, and reporting remain independent of the framework or model provider that produced the execution.

```mermaid
flowchart TD
    A[AI Agent] --> B[Framework Integration Adapter]
    B --> C[Event Normalization]
    C --> D[Event Dispatcher]
    D --> E[Tracing Service]
    E --> F[AgentGuard Core / lifecycle]
    E --> G[Trace Recorder]
    E --> H[Storage Backend]
    H --> J[Observability: spans, metrics, failures, export]
    H --> I[CLI / Dashboard]
    J --> I
```

Adapters for LangGraph, LangChain, and the OpenAI Agents SDK are implemented. All are optional integrations and not dependencies of the core framework.

## Component responsibilities

### Integration interface

The integration interface defines the common contract for framework adapters. It covers how an adapter attaches to an execution, observes supported lifecycle and tool events, and forwards them for normalization. The contract must support synchronous and asynchronous execution without exposing framework-specific types to the core.

### Framework adapters

Adapters contain framework-specific capture logic and dependency handling. They may use public framework extension points, callbacks, or event streams, but must not require monkey-patching or private framework APIs. Targets are:

- LangGraph (implemented).
- LangChain (implemented).
- OpenAI Agents SDK (implemented).
- CrewAI later.

Each adapter is independently optional and should be installable without changing the base AgentGuard SDK.

### Event normalization

Normalization converts framework-specific callbacks or events into standardized AgentGuard events. A normalized event should preserve:

- Event timestamp.
- Source and event type.
- Execution ordering.
- Run, step, and parent-child relationships.
- Tool name and call identity when applicable.
- Relevant payload and metadata without forcing a provider-specific schema.

Unsupported framework events are handled transparently: the adapter may omit them or represent them as an explicitly unsupported event, but must not corrupt the run lifecycle or fail solely because an unrelated event is unknown.

### Event dispatcher

The dispatcher delivers normalized events to the core execution system. It is responsible for routing events consistently and providing one boundary between capture and domain processing. It should not contain framework-specific branching or persistence policy.

### Core domain

The framework-independent core models the execution concepts used across integrations:

- `AgentRun`: the complete captured execution and its lifecycle state.
- `Trace`: the structured record of execution activity.
- `TraceStep`: an ordered unit of agent execution.
- `ToolCall`: a request to, execution of, and result from a tool.
- `RunStatus`: the normalized lifecycle status of a run.

The core owns domain rules such as lifecycle validity, execution relationships, and the data needed by testing and regression features. It must not import LangGraph, LangChain, an LLM SDK, or any other framework/provider package.

### Trace recorder

The trace recorder consumes normalized events and builds in-memory event traces. It owns per-run event ordering and tolerates synchronous and asynchronous event arrival according to the ordering guarantees provided by the adapter and dispatcher. Core lifecycle functions remain responsible for valid execution transitions. Step and tool-call relationships are derived from the events by the observability package.

### Storage

Storage persists normalized runs and traces independently of the framework integration that produced them. SQLite is the initial local persistence backend, accessed through the storage boundary. Storage APIs should accept AgentGuard domain data rather than framework objects, allowing other backends to be considered later without changing adapters or the core.

### Observability

`agentguard.observability` derives spans, durations, token and cost figures, and failures from stored events, and exports them. It reads through the storage boundary, stores nothing, and knows no framework. See the [design](observability-architecture.md).

### Testing and evaluation

`agentguard.testing` checks a recorded execution against a test case, and `agentguard.evaluation` scores it, stores the results next to the traces, and compares them. Both read traces through the storage boundary, never change them, and know no framework. See the [design](evaluation-architecture.md).

### CLI and dashboard

The CLI lists, inspects, measures, and exports stored runs, tests and evaluates agents, and compares evaluations. The dashboard is planned. The CLI and the dashboard are downstream consumers and must not reach into framework adapters to reconstruct execution state.

## Execution capture flow

1. An AI agent begins execution in its native framework.
2. The selected framework adapter attaches through a supported public integration point.
3. The adapter observes available lifecycle, step, and tool-call signals.
4. The normalization layer maps those signals to AgentGuard events while retaining timestamps, ordering, and relationships.
5. The dispatcher forwards normalized events to the tracing service.
6. The tracing service coordinates core lifecycle transitions, the trace recorder, and storage.
7. The storage backend persists the resulting run and normalized events. `TraceStep` and `ToolCall` remain domain concepts that no adapter produces.
8. The observability package derives spans and figures from the stored events when the CLI or an application reads them.

The capture path is observational. AgentGuard should not change the agent's execution semantics or require the agent to use a particular LLM provider.

## Integration adapter design

An adapter should have three clear responsibilities:

1. Connect to the framework using supported public APIs.
2. Capture the framework signals available for the current execution mode.
3. Emit normalized AgentGuard events through the integration interface.

An adapter should not own domain persistence, test assertions, regression logic, or dashboard concerns. It should also avoid assumptions about a specific model provider. Where a framework offers both synchronous and asynchronous APIs, the adapter should expose both paths through the same normalized event contract.

## Event normalization strategy

AgentGuard events form the stable internal boundary. Framework adapters may have different names and granularity for equivalent actions, so normalization maps them to common event categories and domain identifiers. The normalized representation should be extensible for metadata while keeping required fields small and predictable.

Ordering is preserved using source timestamps and adapter-provided sequence information where available. Parent execution identifiers connect nested steps and tool calls. If a framework does not provide a field, the adapter records the strongest available representation rather than inventing provider-specific semantics.

Errors, cancellations, and incomplete executions are normalized as lifecycle outcomes. Unknown or unsupported events remain non-fatal and are reported transparently where useful.

## Dependency boundaries

The dependency direction is intentionally one-way:

```text
Framework adapter -> normalization -> dispatcher -> core -> recorder -> storage
                                                                         ^
                                     CLI / dashboard readers -> observability
```

- Core imports no framework-specific packages.
- Integrations depend on the integration contract and normalization boundary.
- Optional framework packages are declared only by their corresponding optional integration.
- Storage depends on AgentGuard domain models, not on adapters.
- Observability depends on the core models and the storage protocol, not on integrations.
- CLI and dashboard code consume core, storage, or observability interfaces, not private framework state.
- No LLM provider is required by the core.

## Architectural trade-offs

Integration-first capture keeps the core portable and makes framework support replaceable, but each adapter requires careful maintenance as its framework evolves. Normalization provides a stable testing and storage surface, but it can lose framework-specific detail unless extensible metadata is retained. Public API integration is more durable and safer than monkey-patching, though it may expose fewer low-level events. SQLite keeps local setup simple and maintainable, while larger-scale persistence can be considered behind the storage boundary later.

The architecture favors explicit boundaries and a small common event model over a universal abstraction that attempts to represent every framework feature. Unsupported events are therefore acceptable when they can be handled without compromising trace integrity.

## Future integration expansion

New integrations should implement the common adapter contract, add only their own optional dependencies, and provide normalization tests for lifecycle, step, tool-call, error, cancellation, and unsupported-event cases. Adding an integration must not require changes to the core domain or force existing users to install the new framework.

LangGraph was the first target and established the adapter and event-normalization patterns; LangChain and the OpenAI Agents SDK followed the same boundary. CrewAI can follow it once its supported public capture mechanisms and event semantics are evaluated.
