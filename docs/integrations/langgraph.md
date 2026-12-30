# LangGraph Integration

Status: implemented and tested with LangGraph `0.6.11`. This integration uses public graph streaming methods; it does not inspect private runtime state or construct graphs for the caller.

## Installation

Install the optional extra with:

```shell
uv sync --extra dev --extra langgraph
# Or, for an installed package:
python -m pip install "agentguard[langgraph]"
```

The project currently declares the extra as `langgraph>=0.2,<1.0`, but the adapter's verified compatibility is limited to LangGraph `0.6.11`. Core AgentGuard imports do not require LangGraph. Call `LangGraphAdapter.check_optional_dependency()` when an application requires the native LangGraph package; it raises `MissingOptionalDependencyError` when the package is unavailable and `UnsupportedFrameworkVersionError` for an unverified version. Graph-like test doubles can be used without installing LangGraph.

## Setup and synchronous use

The caller constructs and compiles the graph, creates a `TracingService`, and supplies a stable AgentGuard `run_id`:

```python
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from agentguard.config import StorageConfig
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService


class State(TypedDict):
    value: int


builder = StateGraph(State)
builder.add_node("increment", lambda state: {"value": state["value"] + 1})
builder.add_edge(START, "increment")
builder.add_edge("increment", END)
compiled_graph = builder.compile()

storage = create_storage_backend(StorageConfig(Path("agentguard.sqlite")))
tracing_service = TracingService(storage, TraceRecorder())

adapter = LangGraphAdapter(tracing_service)
adapter.start(config={"agent_name": "my-graph", "stream_mode": "updates"})
observation = adapter.observe(compiled_graph, run_id=uuid4())
observation.consume({"value": 1})
storage.close()
```

`consume()` invokes the documented `compiled_graph.stream(input, stream_mode=...)` method. `graph_config` may be supplied in adapter configuration when the graph invocation needs a documented LangGraph config:

```python
adapter.start(
    config={
        "stream_mode": "updates",
        "graph_config": {"configurable": {"thread_id": "thread-1"}},
    }
)
```

## Asynchronous use

`LangGraphObservation.aconsume()` invokes `compiled_graph.astream(...)` directly:

```python
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from agentguard.config import StorageConfig
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService


class State(TypedDict):
    value: int


builder = StateGraph(State)
builder.add_node("increment", lambda state: {"value": state["value"] + 1})
builder.add_edge(START, "increment")
builder.add_edge("increment", END)
compiled_graph = builder.compile()

storage = create_storage_backend(StorageConfig(Path("agentguard-async.sqlite")))
tracing_service = TracingService(storage, TraceRecorder())
adapter = LangGraphAdapter(tracing_service)
adapter.start(config={"stream_mode": "updates"})
observation = adapter.observe(compiled_graph, run_id=uuid4())
await observation.aconsume({"value": 1})
storage.close()
```

Events are forwarded as each stream item is consumed. The adapter itself introduces no background thread or queue.

The synchronous storage of this example blocks the event loop during each write. To avoid that, pass an [`AsyncTracingService`](../async-persistence.md#langgraph) to the adapter. It then awaits the storage of each item.

## Supported stream modes

The adapter supports the public modes below:

| Mode | AgentGuard mapping | Notes |
| --- | --- | --- |
| `updates` | `step_completed`; `custom` for an interrupt | Preserves the node-keyed state update. If one node produced it, `name` is the node and `step_kind` is `node`; `cached` marks a result from the node cache. It does not infer a step start. |
| `messages` | `agent_message` | Preserves the `(message_chunk, metadata)` pair; Pydantic message objects are serialized through `model_dump()`. |
| `custom` | `custom` | Supported when the graph emits custom data; no custom event is fabricated. |
| `debug`, `values`, `checkpoints`, `tasks` | `custom` | Retains mode-specific data as a diagnostic payload; no undocumented lifecycle schema is assumed. |
| `list[str]` multi-mode | mode-specific mapping | Consumes documented `(mode, chunk)` tuples. |

Each supported mode is normalized and forwarded through `TracingService`; `TraceRecorder` assigns its final sequence. Diagnostic modes are preserved as `custom` events rather than interpreted as step, tool, or lifecycle transitions. The adapter does not claim an `events` mode because it is not part of the verified LangGraph 0.6.11 contract.

## Lifecycle and persistence

`run_id` is mandatory. The adapter never fabricates an execution identifier. Before consuming the first item it persists a running `AgentRun` and records `run_started`. Normal exhaustion completes the run and records `run_completed`; a graph or normalization exception fails the run, records `run_failed`, and re-raises the original exception. The event has the type of the exception and its [category](../tracing.md#error-categories) if the class is known, but not the message. The measured duration of the run is stored in `metadata["timing"]`. A graph that stops at an `interrupt()` completes the run. One observation handle cannot be reused.

Closing an observation is idempotent. In an event loop, use `await observation.aclose()` instead of `close()`, which can block. A closed handle cannot be consumed. If a running handle is closed, the AgentRun is cancelled and no synthetic terminal trace event is emitted. Async cancellation propagates `asyncio.CancelledError`, cancels the AgentRun, marks the handle inactive, and closes the async stream when it exposes `aclose()`. Terminal processing is guarded so completion/failure is not emitted twice.

Instrumentation failures from normalization, `TracingService`, or storage are not swallowed and can interrupt consumption. If failure cleanup itself fails, the original graph/instrumentation exception remains the propagated error. The adapter does not retry, isolate, or renumber tracing writes. The storage of an `AsyncTracingService` [repeats](../reliability.md#retries) writes while the database is locked.

Use a `TracingService` with `SQLiteStorageBackend`, or an `AsyncTracingService` with `AsyncSQLiteStorageBackend`, to persist the resulting run and events. The adapter does not write storage directly and does not alter recorder or service sequencing behavior.

## Limitations

- `updates` exposes node state updates, not a universal node-start/end lifecycle. The adapter records the observable completion-like update only. Its spans have no start, duration, or parent, and the node that failed is not named. The other modes create no spans.
- Model calls, token usage, and costs are not recorded. For these, and for durations, observe the compiled graph with the [LangChain adapter](langchain.md) instead; see the [comparison](../tracing.md#what-each-integration-records).
- `messages` exposes model message chunks and metadata when LangGraph emits them, but does not guarantee provider usage, request/response timing, or a separate LLM lifecycle for every model invocation.
- Tool calls are retained inside state/message payloads when present; this adapter does not claim a reliable, separate tool lifecycle from the tested stream modes.
- Nested graphs and parent-child relationships are preserved only when present in the emitted metadata/state. No private namespace or runtime structure is inspected.
- Token chunks can produce multiple `agent_message` events. The adapter does not aggregate them.
- `custom` requires the graph itself to emit custom data. The adapter does not synthesize custom events.
- Tested behavior is pinned to LangGraph `0.6.11`; future versions must pass the compatibility check and integration suite before widening the claim. Cancellation and lifecycle cleanup are covered by deterministic adapter tests; real LangGraph tests cover sync/async completion, messages, failures, and SQLite persistence.

Official references: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), [streaming](https://docs.langchain.com/langsmith/streaming), and [runtime](https://docs.langchain.com/oss/python/langchain/runtime).

## Troubleshooting

- `MissingOptionalDependencyError`: install `agentguard[langgraph]` or run `uv sync --extra langgraph`, then call `LangGraphAdapter.check_optional_dependency()`.
- `UnsupportedFrameworkVersionError`: use the verified LangGraph `0.6.11` release or rerun the compatibility suite before widening support.
- `AdapterError` for a stream mode: use `values`, `updates`, `messages`, `custom`, `debug`, `checkpoints`, or `tasks`.
- Missing events: confirm the graph emits the selected stream mode. A mode cannot expose activity the graph/runtime did not publish.
- Persistence errors: inspect the underlying `TracingService`/storage exception. The adapter does not retry or renumber accepted events.
