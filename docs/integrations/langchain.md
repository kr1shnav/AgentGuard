# LangChain Integration

Status: implemented and tested with `langchain-core` 1.7.5, 1.9.5, and 1.9.8. The adapter observes a runnable that you build and call; it uses public callbacks and `Runnable` methods only. For the reasoning behind it, see the [design document](langchain-design.md).

## Installation

```shell
# In a checkout of this repository:
uv sync --extra dev --extra langchain
# For an installed package:
python -m pip install "agentguard[langchain]"
```

The extra installs `langchain-core`, not the larger `langchain` package. AgentGuard itself imports without either.

## Supported versions

`langchain-core>=1.7.5,<2.0`. Any other version raises `UnsupportedFrameworkVersionError`. The complete LangChain test suites were run on:

| `langchain-core` | Python |
| --- | --- |
| 1.7.5 | 3.11, 3.14 |
| 1.9.5 | 3.12, 3.14 |
| 1.9.8 | 3.14 |

Other versions in the range are accepted but untested.

### With `langchain` agents

An agent from `langchain.agents.create_agent` is a runnable and can be observed directly. This was checked once, by hand, with `langchain` 1.7.1, `langchain-core` 1.9.8, `langgraph` 1.3.6, and a fake tool-calling model: `invoke`, `ainvoke`, `stream`, and `astream` recorded the model and tool calls. It is not part of the test suite.

`langchain>=1.0` requires `langgraph>=1.0`, so it cannot be installed together with the `agentguard[langgraph]` extra (`langgraph==0.6.11`). Use only the `langchain` extra in such an environment, and state `langchain>=1.0` explicitly: given an unbounded `langchain`, a resolver may silently select a very old release (0.0.27 in our check) instead of reporting the conflict.

## Synchronous use

The examples use fake models and need no API key. Each is a complete script.

```python
from uuid import uuid4

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

prompt = ChatPromptTemplate.from_template("Capital of {country}?")
chain = prompt | FakeListChatModel(responses=["Paris"]) | StrOutputParser()

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    adapter.start(config={"agent_name": "geographer"})

    run_id = uuid4()
    print(adapter.observe(chain, run_id=run_id).invoke({"country": "France"}))
    print(storage.get_run(run_id).status)
```

```text
Paris
completed
```

`observe()` returns a handle for one execution. Its `invoke`, `ainvoke`, `stream`, and `astream` take the same arguments as the runnable's and return the same results. The adapter can be reused; the handle and the `run_id` cannot.

## Asynchronous use

```python
import asyncio
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService


async def double(value: int) -> int:
    return value * 2


async def main() -> None:
    with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
        handles = [adapter.observe(RunnableLambda(double), run_id=uuid4()) for _ in range(3)]
        print(await asyncio.gather(*(h.ainvoke(n) for n, h in enumerate(handles))))


asyncio.run(main())
```

```text
[0, 2, 4]
```

This example uses the synchronous storage, which blocks the event loop during each write. To avoid that, pass an [`AsyncTracingService`](../async-persistence.md#langchain) to the adapter.

## Streaming

The run starts when the first chunk is requested and ends when the stream is exhausted or closed. Use `aclosing` (or `closing` for `stream`) if you may stop early; otherwise the run stays `running` until the iterator is closed.

```python
import asyncio
from contextlib import aclosing
from uuid import uuid4

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService


async def main() -> None:
    chain = FakeListChatModel(responses=["Paris"]) | StrOutputParser()
    with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))

        complete = uuid4()
        async for chunk in adapter.observe(chain, run_id=complete).astream("Capital of France?"):
            print(chunk, end="|")
        print()

        partial = uuid4()
        stream = adapter.observe(chain, run_id=partial).astream("Capital of France?")
        async with aclosing(stream):
            print(await anext(stream))

        print(storage.get_run(complete).status, storage.get_run(partial).status)


asyncio.run(main())
```

```text
P|a|r|i|s|
P
completed cancelled
```

## Tools

A tool that raises is recorded as `tool_failed`, and its exception reaches the caller unchanged.

```python
from uuid import uuid4

from langchain_core.tools import tool

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService


@tool
def divide(a: int, b: int) -> float:
    """Divide a by b."""
    return a / b


with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    for divisor in (3, 0):
        run_id = uuid4()
        try:
            print("result:", adapter.observe(divide, run_id=run_id).invoke({"a": 6, "b": divisor}))
        except ZeroDivisionError as error:
            print("raised:", error)
        for event in storage.get_events(run_id):
            if event.event_type in ("tool_completed", "tool_failed"):
                print(event.event_type, event.payload.get("output"), event.payload.get("error"))
```

```text
result: 2.0
tool_completed 2.0 None
raised: division by zero
tool_failed None {'type': 'ZeroDivisionError', 'message': 'division by zero'}
```

## Nested chains

Each start event has a `step_id`, and `payload["parent_step_id"]` names its parent step.

```python
from uuid import uuid4

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

answer = FakeListChatModel(responses=["Paris"]) | StrOutputParser()
agent = RunnableLambda(lambda question: answer.invoke(question).upper(), name="agent")

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    adapter.observe(agent, run_id=run_id).invoke("Capital of France?")
    events = storage.get_events(run_id)

children = {}
for event in events:
    if event.step_id and event.event_type.endswith("_started"):
        children.setdefault(event.payload["parent_step_id"], []).append(event)


def show(parent: str | None = None, depth: int = 0) -> None:
    for event in children.get(parent, []):
        print("  " * depth + f"{event.payload['name']} ({event.payload['step_kind']})")
        show(str(event.step_id), depth + 1)


show()
```

```text
agent (chain)
  RunnableSequence (chain)
    FakeListChatModel (chat_model)
    StrOutputParser (chain)
```

## Reading traces

From Python, open the same database and use `get_run`, `get_events`, or `list_run_ids`. The adapter and LangChain are not needed for this.

```python
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agentguard.config import StorageConfig
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

config = StorageConfig("agentguard.sqlite")
with create_storage_backend(config) as storage:
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    adapter.observe(RunnableLambda(abs, name="absolute"), run_id=uuid4()).invoke(-5)

with create_storage_backend(config) as storage:
    for run_id in storage.list_run_ids():
        run = storage.get_run(run_id)
        print(run.agent_name, run.status, run.metadata["observation"])
        for event in storage.get_events(run_id):
            print(event.sequence, event.event_type, event.payload.get("name", "-"))
```

```text
langchain completed {'failure_count': 0, 'anomaly_count': 0, 'incomplete_steps': []}
1 run_started -
2 step_started absolute
3 step_completed absolute
4 run_completed -
```

From the command line:

```shell
agentguard --database-url agentguard.sqlite list-runs
agentguard --database-url agentguard.sqlite show-run RUN_ID
agentguard --database-url agentguard.sqlite show-trace RUN_ID
```

`show-run` prints the run and its metadata. `show-trace` prints the sequence, type, time, event ID, and step ID of each event, but not payloads; read those from Python.

`inspect-run`, `metrics`, and `export` show the spans, failures, timing, and tokens derived from the events; see [Traces](../tracing.md), [Metrics](../metrics.md), and [Export](../export.md).

## Configuration

Options are passed to `adapter.start(config={...})` and apply to handles created afterwards. Unknown options raise `AdapterError`.

| Option | Default | Meaning |
| --- | --- | --- |
| `agent_name` | `"langchain"` | Name stored on the run |
| `runnable_config` | `None` | Default LangChain config. A top-level key given to the call replaces the same key here; values are not merged |
| `capture_io` | `True` | Store inputs, outputs, custom event data, and error messages |
| `on_observation_error` | `"raise"` | `"raise"` or `"warn"`; see [Failures](#lifecycle-and-failures) |

Your own callbacks, in either config, keep working next to the adapter's.

## What is recorded

| LangChain activity | Events |
| --- | --- |
| The observed call | `run_started`, then `run_completed` or `run_failed` |
| Chain, prompt, parser, lambda, graph node, retriever | `step_started`, then `step_completed` or `step_failed` |
| Text or chat model | `llm_started`, then `llm_completed` or `llm_failed` |
| Tool | `tool_started`, then `tool_completed` or `tool_failed` |
| Custom event, retry callback, legacy agent action | `custom` |

Token usage is stored when the model reports it. End events have the measured duration of the operation, and for a streamed model call the time to its first token. An answer from LangChain's model cache is marked `cached`. Errors of known classes have a [category](../tracing.md#error-categories). Payload fields are listed in the [design document](langchain-design.md#payload).

## Lifecycle and failures

| Outcome | Run status | Last event |
| --- | --- | --- |
| Returned, or stream exhausted | `completed` | `run_completed` |
| Raised | `failed` | `run_failed`; your exception is re-raised |
| Cancelled, or stream closed early | `cancelled` | No terminal event |
| `handle.close()` during execution | `cancelled` | No terminal event; the execution continues unobserved |

If the run cannot be stored at the start, the call raises before your runnable is executed. A later storage failure does not interrupt the runnable. It is logged and kept in `handle.failures`, and if the execution succeeded, `LangChainObservationError` is raised afterwards. The error carries the `result`, so do not repeat the call to obtain it:

```python
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agentguard.integrations.langchain import LangChainAdapter, LangChainObservationError
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService


class UnreliableStorage(SQLiteStorageBackend):
    def save_event(self, event):
        if event.event_type == "step_started":
            raise OSError("disk full")
        super().save_event(event)


with UnreliableStorage("agentguard.sqlite") as storage:
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    try:
        result = adapter.observe(RunnableLambda(abs), run_id=run_id).invoke(-5)
    except LangChainObservationError as error:
        result = error.result
        print("not recorded:", error.failures)
    print("result:", result)
    print("stored:", [event.sequence for event in storage.get_events(run_id)])
```

```text
not recorded: (OSError('disk full'),)
result: 5
stored: [1, 3, 4]
```

For streams `result` is `None`, because the chunks were already delivered. With `"warn"` nothing is raised; check `handle.failures`. If the execution itself fails, you get its own exception, with a note about any observation failures.

`run.metadata["timing"]` holds the measured `duration_seconds` of the run. `run.metadata["observation"]` holds `failure_count`, `anomaly_count` (inconsistent callbacks, not recorded), and `incomplete_steps`. A failure to write the final status or event cannot be counted there; it appears only in `handle.failures` and the raised error. If the final status is lost, the stored run remains `running`.

## Sensitive data

Prompts, model responses, tool arguments, results, and error messages are stored in plain text by default. `capture_io=False` omits them, but still stores:

- names, tags, metadata, model parameters, token usage, tool call IDs, and exception types;
- `configurable` values which the framework copies into metadata. `langchain-core` copies `model` and `checkpoint_ns`. For a compiled graph, LangGraph 0.6.11 copies every top-level string and number, **including keys such as `api_key`**; LangGraph 1.3.6 copied only `thread_id` in our check.

Metadata values are replaced with `"[redacted]"` when their key looks like a credential, such as `api_key`, `password`, `client_secret`, or `access_token`. This recognizes key names only, so still avoid putting secrets in tags, metadata, or `configurable`. Inputs, outputs, and error messages are not redacted. Component constructor arguments are not stored. Nothing is encrypted, so protect the database file.

## Known limitations

**Usage**

- Every execution needs a new `run_id` and a new handle.
- There is no `batch` method. Use one handle per input, or observe a lambda that calls `batch`, which gives one run with a step per input.
- A thread started with `threading.Thread` does not inherit callbacks, so its steps are missing. Accept a `config: RunnableConfig` parameter in your function and pass it to the inner call.

**Storage and memory**

- With a `TracingService`, SQLite writes happen inside the callbacks and block the event loop. If another connection holds the write lock, each write waits for up to about five seconds, then fails. Use an `AsyncTracingService` to avoid both; see [Asynchronous Persistence](../async-persistence.md#langchain).
- `TraceRecorder` keeps all events in memory and the adapter does not remove them. In a long-lived process, call `recorder.clear_run(run_id)` after each run; stored events are not affected.
- There is no exactly-once guarantee. A lost write leaves a gap in the sequence. Only [asynchronous persistence](../reliability.md) repeats writes and can recover lost events.

**Trace content**

- Streamed tokens are not recorded, only the final model response and the time to the first token.
- When a chain is streamed, its start event has the placeholder input `{"input": ""}`. The real input is on its end event.
- Callbacks that arrive after the run has ended are not recorded; they are logged and counted in `handle.late_event_count`. Steps still open at the end are listed in `incomplete_steps`. Closing an asynchronous stream early typically causes both.
- Cancelled runs have no terminal event.
- LangGraph's `interrupt()` and `Command(graph=Command.PARENT)` are exceptions internally, so the affected steps are recorded as `step_failed` although the run completes. These events have `control_flow: true`, and the spans are `interrupted`, not `failed`.
- A tool error consumed by `handle_tool_error` is recorded as `tool_failed` with `handled: true` only if the tool was invoked with a tool call ID. Otherwise LangChain returns a plain string and the event is `tool_completed`.

**Testing**

- All tests use fake models. No real model provider has been tested.

## Troubleshooting

| Symptom | Cause and action |
| --- | --- |
| `MissingOptionalDependencyError` | Install the `langchain` extra |
| `UnsupportedFrameworkVersionError` | Install `langchain-core>=1.7.5,<2.0` |
| `AdapterError`: handle cannot be reused, or run is already stored | Call `observe()` again with a new `uuid4()` |
| `AdapterError`: `run_id` must be a UUID | Pass a `uuid.UUID`, not a string |
| `LangChainObservationError` | Your call succeeded; use `error.result` and inspect `error.failures` |
| Storage failures under load | Another process may hold the SQLite write lock; use a separate database per process, or [asynchronous persistence](../reliability.md#retries), which repeats writes |
| Steps missing | Look for a raw thread, and for "was not recorded" warnings from the `agentguard` loggers |
| Run stays `running` | A stream was not exhausted or closed, the process stopped, or the final write failed |
