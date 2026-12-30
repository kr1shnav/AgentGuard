# LangChain Adapter Design

Status: design reference for `agentguard.integrations.langchain`. It applies the boundaries in [adapter-architecture.md](adapter-architecture.md) to LangChain and records the framework behaviour the design relies on. For installation and use, see the [user guide](langchain.md).

## Approach

`LangChainAdapter` implements the common `Adapter` protocol. `observe(runnable, run_id=...)` returns a single-use `LangChainObservation` that executes the caller's runnable through its public `invoke()`, `ainvoke()`, `stream()`, or `astream()` method. For that one call the observation adds its own callback handler to the public `config["callbacks"]` value. Without explicit callbacks, those inherited from an enclosing runnable are passed on, because LangChain would otherwise drop them.

```mermaid
flowchart LR
 U[Caller] --> O[LangChainObservation]
 O -->|public invoke / stream + config| L[LangChain runnable]
 L -->|BaseCallbackHandler methods| H[Callback handler]
 H --> C[LangChainCallbackEvent]
 C --> N[Normalizer]
 N --> S[TracingService.record_event]
 O -->|run lifecycle| S
```

| Module | Responsibility | Imports LangChain |
| --- | --- | --- |
| `events.py` | `LangChainCallbackEvent`, an immutable record of one callback | No |
| `normalizer.py` | Pure mapping from a callback record to `TraceEvent` | No |
| `compat.py` | Optional dependency and version check | Only lazily, when checked |
| `handler.py` | `BaseCallbackHandler` subclass which only captures and forwards | Yes, `langchain_core` |
| `adapter.py` | Adapter, observation, callback tracking | Only lazily, when an execution starts |

The run lifecycle and failure policy (`observation.py`) and the total JSON conversion (`serialization.py`) are framework-independent and shared by adapters in `agentguard.integrations`.

LangChain is imported only when an execution is observed, so AgentGuard and `agentguard.integrations.langchain` import without LangChain installed. No existing abstraction is replaced: `TraceRecorder` still assigns sequences and `TracingService` still persists.

## Dependency and compatibility

The callback API lives in `langchain-core`, so the `agentguard[langchain]` extra depends on `langchain-core>=1.7.5,<2.0` and not on the larger `langchain` distribution. An installed version outside this range raises `UnsupportedFrameworkVersionError`.

The lower bound is behavioural. In isolated environments, versions before 1.7.5 (0.3.86, 1.0.0, 1.1.2, 1.4.9) did not call `on_tool_error` when a tool was cancelled, and 1.0.0 and earlier did not provide `tool_call_id`. Versions 1.7.5, 1.9.5, and 1.9.8 behaved equivalently for the signals used here.

## Verified framework behaviour

Dispatch semantics are largely undocumented upstream. These points come from experiments and are pinned by tests where the adapter depends on them.

| Behaviour | Consequence |
| --- | --- |
| Closing a synchronous sequence stream early reports `on_chain_end` at the root | The run outcome comes from the observed call, never from a root callback |
| `with_fallbacks()` can produce several parentless runs, one of them failed, in a successful call | Same as above; a parentless run is not treated as the AgentGuard run |
| Synchronous `batch()` and `RunnableParallel` call the handler from several threads | State changes and forwarding are serialized with a lock |
| With `run_inline=False`, async dispatch can deliver a start after cancellation | The handler sets `run_inline=True` |
| An exception raised by a handler with `raise_error=True` enters the user's execution, where retries or fallbacks may catch it | The handler sets `raise_error=False` and never raises `Exception`; failures are surfaced after execution |
| Retrievers do not report cancellation; a parallel sibling may finish after its root | Unfinished steps are tracked and reported |
| A streamed chain starts with the placeholder input `{"input": ""}` and reports its input when it ends | The input is also stored on `step_completed` or `step_failed` |
| `name` is absent from most end and error callbacks | The observation completes it from the matching start |

## Identity and relationships

LangChain gives each callback a `run_id` and `parent_run_id`. These identify LangChain operations, not AgentGuard runs:

- `TraceEvent.run_id` is always the caller's AgentGuard run ID.
- `TraceEvent.step_id` is `uuid5(agentguard_run_id, str(langchain_run_id))`. It is stable for the start and end of an operation, needs no shared state, and cannot collide between AgentGuard runs.
- `payload["parent_step_id"]` uses the same derivation for the parent. It is `None` when there is no parent or when the parent is not a step of this run, as when an observation is made inside another runnable.
- The original IDs are retained in `payload["source"]`.

## Event mapping

| LangChain callback | AgentGuard event | `step_kind` |
| --- | --- | --- |
| `on_chain_start` / `end` / `error` | `step_started` / `step_completed` / `step_failed` | `chain` |
| `on_retriever_start` / `end` / `error` | `step_started` / `step_completed` / `step_failed` | `retriever` |
| `on_llm_start`, `on_chat_model_start` | `llm_started` | `llm`, `chat_model` |
| `on_llm_end` / `on_llm_error` | `llm_completed` / `llm_failed` | as started |
| `on_tool_start` / `end` / `error` | `tool_started` / `tool_completed` / `tool_failed` | `tool` |
| `on_retry`, `on_custom_event`, `on_agent_action`, `on_agent_finish` | `custom` | — |

`run_started`, `run_completed`, and `run_failed` are emitted by the observation. A tool whose `ToolMessage` has `status == "error"` maps to `tool_failed` with `handled: true`, because LangChain reports an error consumed by `handle_tool_error` as a normal tool end.

### New event types

`llm_failed` and `step_failed` are added to the standard vocabulary. `tool_failed` and `run_failed` already existed, but a failed model call or step could only be represented as `completed` or `custom`; the first is false and the second hides a failure. `event_type` remains a string, so stored traces and other adapters are unaffected.

Tokens, `on_text`, and `on_stream_event` are not recorded; `on_llm_new_token` is used only to measure the time to the first token. The aggregated model response is in `llm_completed`.

### Payload

```text
source          framework, kind, execution_id, parent_execution_id, event_id (None: LangChain has none)
name            operation name, or None when LangChain supplied none
step_kind       chain | retriever | llm | chat_model | tool
parent_step_id  derived parent, or None
input / output  serialized content (omitted when capture_io is False)
error           type, category if the class is known, and message (message omitted when capture_io is False)
control_flow    true when LangGraph raised the exception to interrupt or redirect a graph
timing          duration_seconds, and time_to_first_token_seconds for streamed model calls; on end events
tags, metadata  LangChain values, when present
model, usage    selected model parameters and token counts, when present
cached          true when a model call was answered from LangChain's cache
tool_call_id    when LangChain supplies one
handled         true when a tool error was consumed by handle_tool_error
data            custom event or agent action content (omitted when capture_io is False)
retry           attempt number and error of an on_retry callback
malformed       names of callback fields that had an unexpected type, when any
```

Only an allow-list of invocation parameters is retained and the `serialized` constructor data is reduced to a name, so credentials held by a component are not copied. Metadata values under credential-like keys are redacted, because LangGraph copies `configurable` values, including an `api_key`, into metadata. Prompts, tool arguments, outputs, and other metadata can still contain sensitive data; `capture_io=False` omits content.

The callbacks carry no source time, so `timestamp` is the UTC time at which the handler received the callback. Durations are measured separately by the handler with a monotonic clock.

## Lifecycle

| Outcome of the observed call | Run status | Terminal event |
| --- | --- | --- |
| Returns, or the stream is exhausted | `completed` | `run_completed` |
| Raises | `failed` | `run_failed`, original exception re-raised |
| `CancelledError`, or the stream is closed early | `cancelled` | None, as with LangGraph |
| `observation.close()` while active | `cancelled` | None; the execution itself continues |

A stream starts its run on first iteration. The inner stream is closed before the run is finished, so synchronous closing callbacks are still recorded. LangChain may leave the inner generators of an asynchronous sequence to the event loop even after `aclose()`; their callbacks then arrive late and the steps are reported as incomplete.

The observation tracks open steps. At the end, unfinished ones are stored under `AgentRun.metadata["observation"]["incomplete_steps"]`; no synthetic end is fabricated. A callback arriving after the end is not recorded, because it would follow the terminal event: it is counted in `late_event_count` and logged. An end without a start, or a repeated start, is logged and counted in `anomaly_count`.

## Failure policy

Agent failures and observation failures are kept apart.

- Failing to persist the run or `run_started`, or a `run_id` that is already stored, raises before the runnable is called.
- Unserializable values do not fail. They become `{"__unserializable__": true, "type": ...}`.
- A normalization, recorder, or storage failure during execution is logged, collected in `observation.failures`, and counted in the run metadata. The user's execution is not disturbed.
- If the execution succeeded, `on_observation_error="raise"` (the default) then raises `LangChainObservationError`, which carries `failures` and the execution `result`. `"warn"` only logs.
- If the execution failed, its own exception is always the one propagated, with a note about observation failures.

The final run status and the terminal event are written independently. A failure of these last writes cannot be counted in the stored metadata; it is only available from the handle and the raised error.

There is no retry and no exactly-once guarantee. A lost event leaves a gap in the persisted sequence.

## Differences from the LangGraph adapter

- LangGraph is observed through stream items; LangChain through callbacks, which gives real start, end, and parent information.
- Execution methods mirror `Runnable` names and return the runnable's own result instead of the last recorded event.
- The version check is a tested range, not a single release.
- Persistence failures are reported after execution instead of interrupting it.

## Implementation order

1. This design. 2. Failure event types in core. 3. Optional dependency. 4. Event normalization. 5. Callback handler. 6. Adapter and tracing integration. 7. Reliability tests and fixes. 8. Real LangChain tests. 9. SQLite and CLI end-to-end tests. 10. User documentation. 11. Release review.

Core vocabulary comes before the dependency because normalization needs it and it is independently testable. The handler is separated from the adapter so callback capture can be verified without lifecycle logic.
