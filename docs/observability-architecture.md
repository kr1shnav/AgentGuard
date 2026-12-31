# Observability Architecture

Status: implemented; design reference for `agentguard.observability` and run queries in `agentguard.storage`. For use, see the guides on [traces](tracing.md), [metrics](metrics.md), [queries](querying.md), and [export](export.md).

## Principle: events are stored, everything else is derived

AgentGuard stores two things: runs and ordered events. Spans, metrics, failures, and exports are computed from them when they are read.

```mermaid
flowchart LR
 A[Framework adapters] -->|TraceEvent| S[(Runs and events)]
 S -->|iter_events| B[TraceBuilder]
 B --> T[RunTrace: spans, issues]
 T --> M[Metrics and cost]
 T --> F[Failures]
 M --> X[Export / CLI]
 F --> X
 S -->|query_runs| X
```

The reasons:

- Every adapter already records steps with a stable `step_id` and `parent_step_id`. Storing spans as well would duplicate them and create a second consistency path.
- Traces recorded by earlier versions gain spans and metrics without a migration, and an improved derivation applies to all of them.
- A crash can lose the end of a trace but cannot leave spans that contradict its events.

The cost is that values which exist only after derivation, such as token totals, cannot be filtered in a database query.

`agentguard.observability` depends on the core models and, for reading, on the storage protocol. It contains no framework names; adapters express framework knowledge through the payload conventions below.

## Model

One run has one trace. The trace has no identity of its own; `run_id` identifies both.

| Model | Meaning |
| --- | --- |
| `RunTrace` | An `AgentRun`, its spans, and the inconsistencies found while building them |
| `Span` | One step: ID, parent, kind, name, status, times, model, usage, error, attributes, and the sequence of its first and last event |
| `TraceIssue` | One inconsistency, such as a missing start or a sequence gap |
| `RunMetrics` | Timing, token, and cost figures of a run, by model and tool |
| `FailureReport`, `Failure` | The error of the run and its failed spans, each with its location |

A span does not contain inputs and outputs. They stay in the events, which the span refers to by sequence.

`TraceStep` and `ToolCall` in the core are not used for this. They require a name, a known start, and a valid order of times, and model a lifecycle being executed. A span describes an observation, in which any of these can be missing. `Trace.steps` remains empty.

### Span kinds

| `SpanKind` | From |
| --- | --- |
| `llm` | `llm_*` events |
| `tool` | `tool_*` events |
| `agent`, `handoff`, `guardrail`, `retriever` | `step_*` events with this `step_kind` |
| `step` | All other `step_*` events, such as a LangChain chain or a LangGraph node |

`Span.step_kind` keeps the framework's own term. A framework concept without a common equivalent is a `step`; it is not forced into another kind.

### Span status

`completed`, `failed`, `interrupted`, or `incomplete`. A span without an end is `incomplete`; whether it is still running follows from the status of the run. A failed tool whose error was returned to the model is `failed` with `handled: true`.

Frameworks also use exceptions for control flow. LangChain reports a LangGraph interrupt as a chain error, for example. The adapter marks these with `control_flow: true`, and the span is `interrupted`, not `failed`.

### Building

`TraceBuilder` consumes events one at a time and keeps no payload content, so memory grows with the number of spans, not with the size of the trace.

- A `*_started` event with a `step_id` starts a span, and a `*_completed` or `*_failed` event ends it.
- Other events with a `step_id`, such as retries, are annotations. They are counted on the span but never change its name, kind, status, or times. They may follow its end.
- A `step_*`, `llm_*`, or `tool_*` end without a `step_id` is a span of its own, identified by the event ID, with an unknown start. LangGraph `updates` are recorded like this.
- Other events without a `step_id`, such as messages, do not create spans.
- The first end of a span counts. Further ones are reported as issues.

Nothing is repaired silently. These issues are reported:

| Issue | Condition |
| --- | --- |
| `missing_start` | An end with a `step_id` but no start. Handoffs are exempt, because a hook reports them as one moment |
| `missing_end` | An open span in a finished run |
| `duplicate_start`, `duplicate_end` | A second start or end of a span |
| `missing_parent`, `parent_cycle` | The parent is not a span of the run, or spans form a cycle. The span, or the first observed span of the cycle, becomes a root and keeps its `parent_id`; the others keep their parents |
| `sequence_gap`, `duplicate_sequence` | Lost or conflicting events |
| `negative_duration` | A span ends before it starts |
| `missing_run_start` | No `run_started` event, although there are other events or the run is over |
| `missing_run_end` | A `completed` or `failed` run without its terminal event. Cancelled and timed-out runs never have one |
| `event_after_run_end` | An event after the terminal event |

Timestamps of different spans are not compared: concurrent callbacks can be recorded slightly out of time order.

## Payload conventions

These keys have a common meaning for every adapter. All are optional.

| Key | Meaning |
| --- | --- |
| `name`, `step_kind`, `parent_step_id` | Identity and place of the step |
| `source` | Framework name and its own identifiers |
| `agent` | Agent performing a model or tool call |
| `model.name`, `model.provider` | Model as reported |
| `usage` | Token counts as reported |
| `error.type`, `error.message` | Exception; the message is absent without content capture |
| `handled` | The error did not end the execution |
| `error.category` | Category determined by the adapter |
| `control_flow` | The exception was not a failure |
| `input`, `output` | Content, if the adapter captures it |
| `update` | A LangGraph update, which is the output of its node |
| `interrupted` | A completed run that waits for a person, so it has no final output |
| `source.mechanism` | `hook` for steps reported without their contents |
| `cached` | The result came from a cache; nothing was executed |
| `guardrail.triggered` | The guardrail tripped |
| `timing.duration_seconds`, `timing.time_to_first_token_seconds` | Measured by the adapter with a monotonic clock |
| `cost.amount`, `cost.currency` | Cost reported by the provider. No bundled adapter supplies it; it is available to custom integrations |

LangGraph `updates` events have `name` and `step_kind: "node"` if one node produced the update, `source.framework`, and `cached`. Its `run_failed` has `error` with the type and category only, since this adapter has no option to exclude content.

## Content

`read_run(run, events)` returns the trace together with a `RunContent`: the output of the run and its tool calls with arguments and results. It is for consumers that need the content, such as [tests](evaluation-architecture.md); spans still have none. It is derived by structure, like everything else.

`RunContent` also tells what the absence of a record means: `is_whole` if nothing indicates that an event is missing, `steps_complete` if every step was observed from its start, and `tool_calls_complete` if there were no other tool calls. The last is false for LangGraph `updates`, which report a node only when it has finished, and for tools that the provider hosts.

## Timing

| Value | Source |
| --- | --- |
| Run duration | Measured with a monotonic clock by the adapter and stored in the run metadata; for older runs derived from `started_at` and `finished_at` |
| Span duration | Measured where the adapter provides `timing`; otherwise derived from event timestamps |
| Trace duration | Derived: earliest to latest event timestamp |
| Time to first token | Measured by the LangChain adapter for streamed model calls; otherwise unknown |

Each duration carries its source, `measured` or `derived`. Derived values depend on the wall clock. If the clock was set back, the value is unknown and an issue is reported; it is never clamped to zero. Sums of span durations are cumulative time, not elapsed time, because spans can overlap.

## Tokens

`TokenUsage` has input, output, total, cached input, cache-write, and reasoning tokens. A value which was not reported is `None`, not zero. If only the total is missing, it is input plus output.

Only `llm` spans are counted. A span below another `llm` span with usage is not counted again, and neither is a call answered from a cache, which repeats the usage of the original call. A span without usage that contains other `llm` spans is represented by them. An aggregate gives the number of calls and of calls with usage, so a partial sum can be recognised.

Cached input and cache writes are parts of the input, and reasoning tokens are part of the output. The OpenAI Agents SDK reports a missing detail as zero, which cannot be told apart from a real zero.

## Cost

There are no built-in prices. The user supplies a `PricingTable` with a currency, a source, an optional date, and prices per million tokens for exactly named models. Amounts are decimals.

An estimate needs a price for the model and known input and output tokens; otherwise the cost is unavailable, with the reason. Cached input and cache writes without their own price are charged as input, and the estimate names this assumption. If the parts exceed the input, the cost is unavailable. Estimated and provider-reported costs are separate figures and are never added. Totals state how many calls they cover.

## Failures

A failure consists of facts: the event that reported it, the failed operation, the path from the root, the parent, the error type, and whether it was handled. `origin` marks a failed span without an unhandled failed direct child, the deepest place at which the failure was observed. It is not called a root cause.

A failure is `recovered` if it was handled or if an enclosing span or the run completed. This covers successful retries and fallbacks, which frameworks do not mark. If a run failed without a failed span, as with SDK tracing disabled, the report has no `Failure`, only the error of the run and its incomplete spans.

The category is only set if the adapter determined it from the exception class: `timeout`, `cancelled`, `rate_limit`, `authentication`, `connection`, `limit_exceeded`, `guardrail`, or `invalid_output`. The OpenAI Agents SDK reports errors on spans as text, so there only the run has a category. Error messages are never interpreted. Everything else is `unclassified`.

## Queries

`StorageBackend` is unchanged, so existing backends remain valid. `QueryableStorage` extends it with `query_runs(RunQuery) -> RunPage` and `iter_events(run_id)`. SQLite implements both.

Filters are status, framework, agent, start time, duration, failures, tool, model, and metadata. They run in SQLite on the existing columns and JSON values. Duration is filtered as `finished_at - started_at` for all runs, because older ones have no measured value. Only two indexes are added; no table or column changes, so a database can still be used by an earlier version. They are created when a database is opened, but only if that is possible without waiting: a database that is read-only or being written to is used without them, and the next opening tries again. Other filters gained little from an index in `scripts/benchmark_observability.py`.

## Export

| Format | Content |
| --- | --- |
| `json` | One document: run, spans, metrics, failures, issues, events |
| `jsonl` | The same records, one per line, for large traces |

Events can be left out of either format for a summary. The formats have a schema name and version, and the reader accepts exactly the current version. The run and events are the authoritative part; a reader restores them and derives the rest again. Exports are written as a stream. OpenTelemetry is not implemented and no compatibility is claimed.

## Privacy

Derivation adds no content to the database. Without content capture, error messages are absent from events and therefore from failures and exports. With it, an export contains everything stored unless content is left out on request.

An export without content is built from an allow-list of descriptive payload and metadata keys, not by removing known content, so that a key added by an integration later is not exported by mistake. The derived records are computed from the reduced events. They therefore lack error messages, and span attributes other than `source.framework` and `guardrail.triggered`, such as tool call IDs, handoffs, and tags. Names are kept. The list is in the [export guide](export.md#leaving-out-content).

## Alternatives not chosen

- **Span table**: duplicates data, needs a migration, and can diverge from the events.
- **OpenTelemetry as the internal model**: its span events and attributes do not cover recorder sequences or missing starts. It can become an export format.
- **New methods on `StorageBackend`**: would invalidate existing implementations.
- **Caching derived traces**: no measurement justifies it.

## Limitations of the sources

- LangGraph `updates` report finished nodes only: starts, durations, parents, and nodes inside subgraphs are unknown. The other stream modes create no spans. Model calls are not recorded, so token and cost figures of such a run say nothing about its actual use. A graph observed through the LangChain adapter has complete spans.
- LangChain reports the models of `with_fallbacks` as siblings of the fallback, not as its children.
- With OpenAI Agents SDK tracing disabled, nested agents and their tokens are missing without an issue, because nothing reports them.
- If a run is observed inside another observed run, both contain the inner model calls. Totals of one run are correct, but adding the two counts them twice.
