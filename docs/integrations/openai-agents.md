# OpenAI Agents SDK Integration

Status: implemented and tested with `openai-agents` 0.28.0, 0.29.0, and 0.30.0. The adapter observes one `Runner` call on an agent that you build; it uses the SDK's public hooks and trace processors only. For the reasoning behind it, see the [design document](openai-agents-design.md).

## Installation

```shell
# In a checkout of this repository:
uv sync --extra dev --extra openai-agents
# For an installed package:
python -m pip install "agentguard[openai-agents]"
```

AgentGuard itself imports without the SDK.

## Supported versions

`openai-agents>=0.28,<0.31`. Any other version raises `UnsupportedFrameworkVersionError`. The SDK is pre-1.0 and may change in any minor version, so later ones are rejected until tested.

The SDK is imported as `agents`. A module or package of your own with that name hides it and is reported as a missing dependency.

## Synchronous use

The examples use the SDK's `ScriptedModel`, which returns prepared answers, and need no API key. Each is a complete script. For a real model, pass its name as `model` and set `OPENAI_API_KEY`.

```python
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])  # Do not send traces to OpenAI; see "Sensitive data".

agent = Agent(name="geographer", model=ScriptedModel([[assistant_message("Paris")]]))

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))

    run_id = uuid4()
    result = adapter.observe(agent, run_id=run_id).run_sync("Capital of France?")
    print(result.final_output)
    print(storage.get_run(run_id).status)
```

```text
Paris
completed
```

`observe()` returns a handle for one execution. Its `run`, `run_sync`, and `run_streamed` take the same arguments as those of `Runner`, without the agent. `run` and `run_sync` return the SDK's own result. The adapter can be reused; the handle and the `run_id` cannot.

## Asynchronous use

```python
import asyncio
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])


async def main() -> None:
    with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
        runs = []
        for city in ("Paris", "Rome", "Madrid"):
            agent = Agent(name="geographer", model=ScriptedModel([[assistant_message(city)]]))
            runs.append(adapter.observe(agent, run_id=uuid4()).run("Name a capital."))
        print([result.final_output for result in await asyncio.gather(*runs)])


asyncio.run(main())
```

```text
['Paris', 'Rome', 'Madrid']
```

This example uses the synchronous storage, which blocks the event loop during each write. To avoid that, pass an [`AsyncTracingService`](../async-persistence.md#openai-agents-sdk) to the adapter. `run_streamed()` then still [blocks at its start](../async-persistence.md#which-methods-block).

## Streaming

`run_streamed()` returns an `ObservedStream`. Iterate its `stream_events()`; the SDK's own `RunResultStreaming` is available as `result`. The run ends when the iteration does. To stop early, call `result.cancel()` and keep iterating until the stream ends.

```python
import asyncio
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])


async def main() -> None:
    model = ScriptedModel([[assistant_message("Paris")], [assistant_message("Rome")]])
    agent = Agent(name="geographer", model=model)
    with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
        adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))

        complete = uuid4()
        stream = adapter.observe(agent, run_id=complete).run_streamed("Capital of France?")
        async for event in stream.stream_events():
            if event.type == "raw_response_event":
                if event.data.type == "response.output_text.delta":
                    print(event.data.delta)
        print(stream.result.final_output)

        stopped = uuid4()
        stream = adapter.observe(agent, run_id=stopped).run_streamed("Capital of Italy?")
        async for event in stream.stream_events():
            stream.result.cancel()

        print(storage.get_run(complete).status, storage.get_run(stopped).status)


asyncio.run(main())
```

```text
Paris
Paris
completed cancelled
```

If you leave the loop without cancelling, the SDK continues the run in the background, and the adapter records it until it ends; see [Known limitations](#known-limitations).

## Tools

By default the SDK turns an exception in a tool into a message for the model, and the run continues. The call is recorded as `tool_failed` with `handled: true`.

```python
from uuid import uuid4

from agents import Agent, function_tool, set_trace_processors
from agents.testing import ScriptedModel, assistant_message, function_call

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])


@function_tool
def divide(a: int, b: int) -> float:
    """Divide a by b."""
    return a / b


model = ScriptedModel(
    [
        [function_call("divide", {"a": 6, "b": 3}, call_id="call_1")],
        [function_call("divide", {"a": 6, "b": 0}, call_id="call_2")],
        [assistant_message("6 / 3 is 2, and 6 / 0 is undefined.")],
    ]
)
agent = Agent(name="calculator", model=model, tools=[divide])

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    print(adapter.observe(agent, run_id=run_id).run_sync("Divide 6 by 3 and by 0.").final_output)
    for event in storage.get_events(run_id):
        if event.event_type in ("tool_completed", "tool_failed"):
            print(event.event_type, event.payload["input"], event.payload.get("handled", False))
```

```text
6 / 3 is 2, and 6 / 0 is undefined.
tool_completed {"a":6,"b":3} False
tool_failed {"a":6,"b":0} True
```

A tool's arguments are on its end event, not on `tool_started`. The error describes what the SDK reports, not the original exception: its type is `SpanError`, and with the default error handling the message is redacted by the SDK. With `failure_error_function=None` the exception ends the run, and the message is kept.

## Handoffs

A handoff is a step of the agent that requests it. The next agent is a step of its own at the top level.

```python
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message, function_call

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])

billing = Agent(name="billing", model=ScriptedModel([[assistant_message("Refund issued.")]]))
triage = Agent(
    name="triage",
    model=ScriptedModel([[function_call("transfer_to_billing", {}, call_id="call_1")]]),
    handoffs=[billing],
)

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    print(adapter.observe(triage, run_id=run_id).run_sync("I want a refund.").final_output)
    for event in storage.get_events(run_id):
        if event.event_type == "step_completed":
            print(event.payload["step_kind"], event.payload["name"], event.payload.get("handoff"))
```

```text
Refund issued.
handoff billing {'from_agent': 'triage', 'to_agent': 'billing'}
agent triage None
agent billing None
```

## Nested agents

An agent used through `Agent.as_tool()` is recorded in the same run, below the tool call. Each start event has a `step_id`, and `payload["parent_step_id"]` names its parent step.

```python
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message, function_call

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])

# emit_traces makes the scripted model report its calls as spans, as OpenAI models do.
translator = Agent(
    name="translator",
    model=ScriptedModel([[assistant_message("Bonjour")]], emit_traces=True),
)
assistant = Agent(
    name="assistant",
    model=ScriptedModel(
        [
            [function_call("translate", {"input": "Hello"}, call_id="call_1")],
            [assistant_message("It is 'Bonjour'.")],
        ]
    ),
    tools=[translator.as_tool("translate", "Translate to French.")],
)

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    adapter.observe(assistant, run_id=run_id).run_sync("Say hello in French.")
    events = storage.get_events(run_id)

children = {}
for event in events:
    if event.step_id and event.event_type.endswith("_started"):
        children.setdefault(event.payload["parent_step_id"], []).append(event)


def show(parent: str | None = None, depth: int = 0) -> None:
    for event in children.get(parent, []):
        label = event.payload["name"] or event.payload.get("agent")
        print("  " * depth + f"{event.payload['step_kind']}: {label}")
        show(str(event.step_id), depth + 1)


show()
```

```text
agent: assistant
  llm: assistant
  tool: translate
    agent: translator
      llm: translator
  llm: assistant
```

## Guardrails

A guardrail that trips has done its work, so its step is completed, with `triggered: true`. The SDK then raises, and the run is failed.

```python
from uuid import uuid4

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    input_guardrail,
    set_trace_processors,
)
from agents.testing import ScriptedModel, assistant_message

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])


@input_guardrail(run_in_parallel=False)
def no_homework(context, agent, text) -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered="homework" in text)


agent = Agent(
    name="tutor",
    model=ScriptedModel([[assistant_message("x = 2")]]),
    input_guardrails=[no_homework],
)

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    try:
        adapter.observe(agent, run_id=run_id).run_sync("Do my homework.")
    except InputGuardrailTripwireTriggered:
        print("rejected")
    print(storage.get_run(run_id).status)
    for event in storage.get_events(run_id):
        if "guardrail" in event.payload:
            print(event.event_type, event.payload["name"], event.payload["guardrail"])
```

```text
rejected
failed
step_completed no_homework {'triggered': True}
```

## Reading traces

From Python, open the same database and use `get_run`, `get_events`, or `list_run_ids`. The adapter and the SDK are not needed for this.

```python
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message

from agentguard.config import StorageConfig
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])

config = StorageConfig("agentguard.sqlite")
with create_storage_backend(config) as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    agent = Agent(name="geographer", model=ScriptedModel([[assistant_message("Paris")]]))
    adapter.observe(agent, run_id=uuid4()).run_sync("Capital of France?")

with create_storage_backend(config) as storage:
    for run_id in storage.list_run_ids():
        run = storage.get_run(run_id)
        print(run.agent_name, run.status, run.metadata["observation"])
        for event in storage.get_events(run_id):
            print(event.sequence, event.event_type, event.payload.get("name", "-"))
```

```text
geographer completed {'failure_count': 0, 'anomaly_count': 0, 'incomplete_steps': []}
1 run_started -
2 step_started geographer
3 llm_started None
4 llm_completed None
5 step_completed geographer
6 run_completed -
```

The name of a model call is the model name. It is `None` on `llm_started`, and on the end event if the model does not report it, as here.

From the command line:

```shell
agentguard --database-url agentguard.sqlite list-runs
agentguard --database-url agentguard.sqlite show-run RUN_ID
agentguard --database-url agentguard.sqlite show-trace RUN_ID
```

`show-run` prints the run and its metadata. `show-trace` prints the sequence, type, time, event ID, and step ID of each event, but not payloads; read those from Python.

`inspect-run`, `metrics`, and `export` show the spans, failures, timing, and tokens derived from the events; see [Traces](../tracing.md), [Metrics](../metrics.md), and [Export](../export.md).

## Configuration

Options are passed to `adapter.start(config={...})` and apply to handles created afterwards. Calling `start()` is optional. Unknown options raise `AdapterError`.

| Option | Default | Meaning |
| --- | --- | --- |
| `agent_name` | Name of the observed agent | Name stored on the run |
| `capture_io` | `True` | Store inputs, outputs, custom span data, and error messages |
| `on_observation_error` | `"raise"` | `"raise"` or `"warn"`; see [Failures](#lifecycle-and-failures) |

SDK options such as `max_turns`, `context`, `session`, and `run_config` are passed to `run`, `run_sync`, or `run_streamed`. Your own `hooks`, agent hooks, and trace processors keep working next to the adapter's.

## What is recorded

| SDK activity | Events |
| --- | --- |
| The `Runner` call | `run_started`, then `run_completed` or `run_failed` |
| Model call | `llm_started`, then `llm_completed` or `llm_failed` |
| Tool | `tool_started`, then `tool_completed` or `tool_failed` |
| Agent, handoff, guardrail, MCP tool listing, custom span | `step_started`, then `step_completed` or `step_failed` |

`payload["step_kind"]` tells the kinds of step apart. Token usage is stored when the model reports it. The duration of the run is measured; those of steps are derived from the timestamps of their events. The time to the first token is not recorded. Payload fields are listed in the [design document](openai-agents-design.md#payload).

Part of this comes from the SDK's tracing. If you disable tracing, the trace has less detail; see [Sensitive data](#sensitive-data).

## Lifecycle and failures

| Outcome | Run status | Last event |
| --- | --- | --- |
| Returned a final output | `completed` | `run_completed` |
| Returned with a tool approval pending, or at a checkpoint | `completed` | `run_completed` with `interrupted: true` |
| Raised, including guardrails and `MaxTurnsExceeded` | `failed` | `run_failed`; your exception is re-raised |
| Cancelled, including `result.cancel()` before an answer | `cancelled` | No terminal event |
| `handle.close()` during execution | `cancelled` | No terminal event; the execution continues unobserved |

If the run cannot be stored at the start, the call raises before the agent is executed. A later storage failure does not interrupt the agent. It is logged and kept in `handle.failures`, and if the execution succeeded, `OpenAIAgentsObservationError` is raised afterwards. The error carries the `result`, so do not repeat the call to obtain it:

```python
from uuid import uuid4

from agents import Agent, set_trace_processors
from agents.testing import ScriptedModel, assistant_message

from agentguard.integrations.openai_agents import (
    OpenAIAgentsAdapter,
    OpenAIAgentsObservationError,
)
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

set_trace_processors([])


class UnreliableStorage(SQLiteStorageBackend):
    def save_event(self, event):
        if event.event_type == "llm_started":
            raise OSError("disk full")
        super().save_event(event)


agent = Agent(name="geographer", model=ScriptedModel([[assistant_message("Paris")]]))

with UnreliableStorage("agentguard.sqlite") as storage:
    adapter = OpenAIAgentsAdapter(TracingService(storage, TraceRecorder()))
    run_id = uuid4()
    try:
        result = adapter.observe(agent, run_id=run_id).run_sync("Capital of France?")
    except OpenAIAgentsObservationError as error:
        result = error.result
        print("not recorded:", error.failures)
    print("result:", result.final_output)
    print("stored:", [event.sequence for event in storage.get_events(run_id)])
```

```text
not recorded: (OSError('disk full'),)
result: Paris
stored: [1, 2, 4, 5, 6]
```

For streams the error is raised at the end of the iteration, and its `result` is the same object as `stream.result`. With `"warn"` nothing is raised; check `handle.failures`. If the execution itself fails, you get its own exception, with a note about any observation failures.

`run.metadata["timing"]` holds the measured `duration_seconds` of the run. `run.metadata["observation"]` holds `failure_count`, `anomaly_count` (1 if the trace processors were replaced during the run), and `incomplete_steps`. A failure to write the final status or event cannot be counted there; it appears only in `handle.failures` and the raised error. If the final status is lost, the stored run remains `running`.

## Sensitive data

There are two separate destinations for your data.

**AgentGuard** stores prompts, model responses, tool arguments, results, and error messages in plain text in your database by default. `capture_io=False` omits them, but still stores:

- the names of agents, tools, handoffs, guardrails, models, and custom spans;
- token usage, tool call IDs, trace and span IDs, and exception types;
- the run metadata: framework, SDK version, and the observation summary.

Do not put secrets in names. In custom span data, values are replaced with `"[redacted]"` when their key looks like a credential, such as `api_key` or `password`. Inputs, outputs, and error messages are not redacted, except for the `authorization` and `headers` of hosted MCP tools. Encrypted reasoning, and binary data in the structured fields of the SDK, are replaced by a marker; binary data embedded in text, such as JSON or an exception message, is not. Contexts, `RunConfig`, `ModelSettings`, and trace metadata are not stored. Nothing is encrypted, so protect the database file.

**The SDK itself** sends traces to OpenAI. This is independent of AgentGuard and on by default whenever an API key is available, even if your agents use another provider's model. AgentGuard neither enables nor disables it. To turn it off:

| Method | Effect on AgentGuard |
| --- | --- |
| `agents.set_trace_processors([])` at startup, before any run | None. It removes the SDK's exporter, and any trace processors added earlier |
| `OPENAI_AGENTS_DISABLE_TRACING=1` | Less detail, see below |
| `agents.set_tracing_disabled(True)` | Less detail |
| `RunConfig(tracing_disabled=True)` for one run | Less detail |

The last three disable SDK tracing altogether, which AgentGuard also reads. It then records agents, model calls, tools, and handoffs from hooks, but:

- a tool that failed with a message to the model appears as `tool_completed`; one that ended the run is an incomplete step;
- guardrails, custom spans, MCP tool listings, and everything inside nested agents are missing;
- a failed model call is an incomplete step of a failed run, and so is the agent.

The two content settings do not replace each other:

- `RunConfig(trace_include_sensitive_data=False)` limits the SDK's export, not AgentGuard. AgentGuard still stores the prompts, responses, and tool data of the observed run. Only content that it can read from spans alone is missing too, such as tool data inside nested agents and some error messages.
- `capture_io=False` limits AgentGuard, not the SDK's export.

To keep content out of both, set both, or remove the exporter and set `capture_io=False`.

## Known limitations

**Usage**

- Every execution needs a new `run_id` and a new handle. This includes resuming after an approval: the resumed call is a separate run, and the two are not linked.
- A stream must be iterated through `ObservedStream.stream_events()`, not through `stream.result`. Otherwise the run stays `running` until `handle.close()`, which records it as `cancelled`.
- If you leave a stream early without `result.cancel()`, the run ends when the SDK's background task does. Keep the event loop and the storage open until then. An error such as `MaxTurnsExceeded`, which the SDK reports only to the consumer, is then recorded as `cancelled`.
- If you leave a stream early but keep its iterator referenced, the SDK may pause the execution. The run stays `running` until you close the iterator, for example with `contextlib.aclosing`, or call `handle.close()`.
- Do not replace the trace processors during a run; the remaining spans are lost. This is counted in `anomaly_count`.

**Storage and memory**

- With a `TracingService`, SQLite writes happen inside hooks and trace processors and block the event loop. If another connection holds the write lock, each write waits for up to about five seconds, then fails. Use an `AsyncTracingService` to avoid both; see [Asynchronous Persistence](../async-persistence.md#openai-agents-sdk).
- `TraceRecorder` keeps all events in memory and the adapter does not remove them. In a long-lived process, call `recorder.clear_run(run_id)` after each run; stored events are not affected.
- There is no exactly-once guarantee. A lost write leaves a gap in the sequence. Only [asynchronous persistence](../reliability.md) repeats writes and can recover lost events.

**Trace content**

- Stream events, including text deltas, are passed through but not recorded, only the final model response.
- A tool waiting for approval appears as `tool_completed` without an output, although it did not run. Look for `interrupted: true` on `run_completed`. With tracing disabled there is no tool event.
- If the model requests several handoffs at once, the SDK follows the first and reports an error on it. That handoff is recorded as `step_failed` although it took place; the others appear only in the model output.
- A failed model call is `llm_failed` only if the model reports the error on a span. With other models it remains an incomplete step; the run is still `failed` with the exception.
- Model calls inside nested agents are recorded only if the model emits spans.
- Events that arrive after the run has ended are not recorded; they are logged and counted in `handle.late_event_count`. Steps still open at the end are listed in `incomplete_steps`.
- Only the error of the run has a [category](../tracing.md#error-categories), because the SDK reports errors on spans as text.
- Cancelled runs have no terminal event. The agent of a cancelled run may appear as `step_completed`, because the SDK ends it without an error.
- If an error handler for `max_turns` provides the answer, the run is `completed` although its agent is `step_failed`.

**Testing**

- All tests use scripted models. Real OpenAI calls, hosted tools, MCP servers, and realtime or voice agents have not been tested.

## Troubleshooting

| Symptom | Cause and action |
| --- | --- |
| `MissingOptionalDependencyError` | Install the `openai-agents` extra; rename any local module called `agents` |
| `UnsupportedFrameworkVersionError` | Install `openai-agents>=0.28,<0.31` |
| `AdapterError`: handle cannot be reused, or run is already stored | Call `observe()` again with a new `uuid4()` |
| `AdapterError`: `run_id` must be a UUID | Pass a `uuid.UUID`, not a string |
| `RuntimeError` from `run_sync` | An event loop is running, as in a notebook; use `await handle.run(...)` |
| `OpenAIAgentsObservationError` | Your call succeeded; use `error.result` and inspect `error.failures` |
| Tool failures, guardrails, or nested agents missing | SDK tracing is disabled; use `set_trace_processors([])` to stop only the export |
| Run stays `running` | A stream was not iterated through `ObservedStream`, the process stopped, or the final write failed |
