# OpenAI Agents SDK Adapter Design

Status: design reference for `agentguard.integrations.openai_agents`. It applies the boundaries in [adapter-architecture.md](adapter-architecture.md) to the OpenAI Agents SDK (`openai-agents`, imported as `agents`) and records the SDK behaviour the design relies on.

## Choosing a capture mechanism

The SDK has no equivalent of LangChain's callbacks, where one mechanism reports every start, end, and error. Each public mechanism was run against the same scenarios on SDK 0.30.0:

| | `RunHooks` | `AgentHooks` | `TracingProcessor` | Stream events |
| --- | --- | --- | --- | --- |
| Scope | One `Runner` call | One agent object, which must be modified | Whole process | `run_streamed()` only |
| Failures | Never reported; a step just does not end | Never reported | Reported on spans | Exception ends the stream |
| Nested `Agent.as_tool()` runs | Not seen | Only if set on the inner agent | Seen, with parents | Not seen |
| Guardrails | Not seen | Not seen | Seen | Not evaluated |
| Parents and timestamps | No | No | Yes | No |
| Model input and output | Always | Always | Only if the model emits a span and sensitive data is allowed | Raw events |
| With tracing disabled | Works | Works | **Nothing is delivered** | Works |
| If the observer raises | **Breaks the user's run** | Breaks the user's run | Logged by the SDK | — |

No single mechanism is sufficient, so the adapter combines three, each for what only it can provide:

1. **The `Runner` call decides the run outcome.** Neither hooks nor spans can: `on_agent_end` fires before an output guardrail rejects the answer, task spans never carry an error, and a cancelled model call ends its spans without one.
2. **Spans provide structure and failures**: agents, tools, handoffs, guardrails, nested runs, and their parents.
3. **`RunHooks` provide model content**, and are the only source when tracing is disabled.

`AgentHooks` are not used because they would modify the caller's agents; the caller's own `AgentHooks` keep working. Stream events are passed through but not recorded.

```mermaid
flowchart LR
 U[Caller] --> O[OpenAIAgentsObservation]
 O -->|public Runner.run / run_sync / run_streamed| R[Runner]
 R -->|RunHooks| C[Capture]
 R -->|TracingProcessor| C
 C --> E[AgentsEvent]
 E --> N[Normalizer]
 N --> S[TracingService.record_event]
 O -->|run lifecycle and outcome| S
```

| Module | Responsibility | Imports the SDK |
| --- | --- | --- |
| `compat.py` | Optional dependency and version check | Only when checked |
| `events.py` | `AgentsEvent`, an immutable record of one observed signal | No |
| `normalizer.py` | Pure mapping from a record to `TraceEvent` | No |
| `capture.py` | Hooks and processor; joins both sources into records | Yes |
| `adapter.py` | Adapter, observation, stream wrapper, outcome | Only when an execution starts |

## Shared code

The LangChain adapter already has the run lifecycle, failure collection, and JSON conversion this adapter needs. With a second user these parts move to framework-independent modules in `agentguard.integrations`: `observation.py` (`RunObservation`) and `serialization.py`. LangChain behaviour does not change.

## Dependency and compatibility

`agentguard[openai-agents]` depends on `openai-agents>=0.28,<0.31`. The SDK is pre-1.0 and its release policy allows breaking changes in minor versions, so only tested minors are accepted. 0.28 is the first version with public functions to inspect and remove a trace processor. The core package is unaffected. The SDK's import name, `agents`, is generic; a local module of that name is reported as a missing dependency.

## Attribution

A trace processor sees every run in the process. Trace IDs cannot separate runs, because concurrent runs inside a caller's `trace()` share one. The adapter therefore sets a `ContextVar` around the `Runner` call. The SDK calls processors synchronously in the context that emits the span, and tasks and worker threads inherit it.

The variable holds all enclosing observations. A run observed inside a tool of another observed run is recorded by both, as a nested run would be without the inner observation.

Each observation registers its own processor with `add_trace_processor()` and removes it with `remove_trace_processor()` when it ends. If the application replaces the processors meanwhile, spans are lost; this is detected at the end and counted as an anomaly.

## Joining hooks and spans

A hook runs inside the span it belongs to, so `get_current_span()` identifies it.

| Signal | Recorded from |
| --- | --- |
| Agent, tool, handoff | Its span. If a hook finds no matching open span, the hook records the step instead, which covers disabled tracing without a separate mode |
| Model call of the observed run | Hooks. The model's own `generation` or `response` span is not recorded again; it contributes the model name and any error |
| Model call of a nested run | Its span, if the model emits one |
| Guardrail, MCP tool listing, custom span | Its span only |
| `task` and `turn` spans | Not recorded. They can be switched off by the user; children are attached to the nearest recorded ancestor |

A model call has failed when its last attempt left an error on the model span and the agent span fails too. A call cancelled while waiting for a retry therefore stays incomplete, and a retried call is one step. A tool error is `handled` when the tool's end hook still ran or its span has an output.

Some errors, such as a blocking input guardrail or an unknown tool, are left only on the `turn` span. An agent whose last turn failed is therefore `step_failed`.

Without tracing, tool failures, guardrails, nested runs, and parents of tools started before their agent are not available. A failed model call is then an incomplete step of a failed run.

## Event mapping

| SDK activity | AgentGuard events | `step_kind` |
| --- | --- | --- |
| Agent | `step_started`, `step_completed`, `step_failed` | `agent` |
| Model call | `llm_started`, `llm_completed`, `llm_failed` | `llm` |
| Tool | `tool_started`, `tool_completed`, `tool_failed` | `tool` |
| Handoff | `step_started`, `step_completed`, `step_failed`; only `step_completed` from a hook, which reports a single moment | `handoff` |
| Guardrail | `step_started`, `step_completed`, `step_failed` | `guardrail` |
| MCP tool listing | `step_*` | `mcp_tools` |
| Custom and other spans | `step_*` | `custom` |

No event type is added. A guardrail that trips has completed its work, so it is `step_completed` with `guardrail.triggered: true`. A tool error which the SDK turned into a message for the model is `tool_failed` with `handled: true`.

`step_id` is `uuid5(agentguard_run_id, source_id)`, where the source ID is the span ID, or a counter within the observation for steps recorded from hooks.

### Payload

```text
source          framework, kind, mechanism (span | hook), execution_id (span ID or None),
                parent_execution_id, trace_id, event_id (None)
name            agent, tool, guardrail, server, or model name
step_kind       see above
agent           name of the agent performing a model or tool call, when known
parent_step_id  nearest recorded ancestor, or None
input / output  content (omitted when capture_io is False)
error           type and message (message omitted when capture_io is False)
model, usage    model name and token counts, when known
tool_call_id    when supplied
handled         true when a tool error was returned to the model
handoff         from_agent, to_agent
guardrail       triggered
agent_config    names of tools and handoffs, and the output type
malformed       names of fields with an unexpected type, when any
```

A tool's input is set on its span only after the start, so it is stored on the terminal event.

Steps have no `timing` and their errors no `category`: the SDK provides timestamps and error texts. The adapter measures the run itself and sets the category of the error on `run_failed`.

## Outcome

| `Runner` call | Run status | Terminal event |
| --- | --- | --- |
| Returns a final output | `completed` | `run_completed` |
| Returns with tool approvals pending or at a checkpoint | `completed` | `run_completed` with `interrupted: true` |
| Raises, including guardrail trips and `MaxTurnsExceeded` | `failed` | `run_failed`, exception re-raised |
| `CancelledError` | `cancelled` | None |
| `observation.close()` while active | `cancelled` | None; the execution continues |

A resumed run is a new `Runner` call and needs a new observation.

### Streaming

`run_streamed()` returns an `ObservedStream` with the SDK's `result` and a `stream_events()` iterator. The SDK reports errors only to the consumer, and `is_complete` can be true before the run has ended, so the end of the iteration decides:

| Consumption | Outcome |
| --- | --- |
| Exhausted | `completed`, or `cancelled` if there is no answer and nothing to resume, as after `result.cancel()` |
| Raises | `failed` or `cancelled` |
| Abandoned early | The SDK lets the run continue in the background, and so does the adapter. The run is recorded when `result.run_loop_task` ends. Errors which the SDK reports only to the consumer, such as `MaxTurnsExceeded`, are then recorded as `cancelled`. If the caller keeps the iterator referenced without closing it, the SDK may pause and the run stays `running` |
| Never iterated | The run remains `running` until `observation.close()`; its outcome cannot be known |

The adapter never cancels or drains the caller's stream.

## Failure policy

As for LangChain. Observers never raise into the SDK. Failures to normalize or persist are logged by type, kept in `observation.failures`, counted in the run metadata, and raised after a successful execution as `OpenAIAgentsObservationError` with the `result`, unless `on_observation_error="warn"`. The caller's exception always wins. Steps without an end are listed in `incomplete_steps`; signals after the end are counted as late. There is no retry and no exactly-once guarantee.

## Privacy

- Payloads are built field by field. Contexts, agents, tools, `RunConfig`, and `ModelSettings` are never serialized: they can hold API keys, headers, and application objects. Trace metadata and span API keys are not read.
- `capture_io=False` omits prompts, inputs, outputs, custom span data, and error messages.
- The `authorization` and `headers` of hosted MCP tools, which can appear in model input and output, are redacted.
- Encrypted reasoning, and binary data in the structured fields of the SDK, are replaced by a marker; binary data embedded in text, such as JSON or an exception message, is not.
- Keys which look like credentials are redacted in custom span data.

The SDK's own export is separate. It sends traces to OpenAI by default when an API key is available, and the adapter neither enables nor disables it. It does not open traces, replace processors, or change `RunConfig`. An application can remove the exporter with `set_trace_processors([])` at startup without affecting AgentGuard, unlike disabling tracing. Conversely, the SDK's `trace_include_sensitive_data` does not limit what hooks deliver to AgentGuard; `capture_io` does.

## Implementation order

1. This design. 2. Shared observation and serialization code. 3. Optional dependency. 4. Normalization. 5. Capture. 6. Adapter. 7. Reliability tests and fixes. 8. SDK integration tests. 9. SQLite and CLI end-to-end tests. 10. User guide and examples. 11. Security and release review.
