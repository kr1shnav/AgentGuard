# Traces, Spans, and Failures

AgentGuard stores a run and its ordered events. When you read a run, it derives a trace from them: spans that form a tree, their durations, and the failures. Nothing derived is written back, so runs recorded by earlier versions can be read in the same way. The reasons are in the [observability architecture](observability-architecture.md).

Related guides: [metrics and cost](metrics.md), [finding runs](querying.md), [export](export.md).

## Example run

The guides use one small run. It is recorded by hand, so that it needs no framework, model, or API key, and always has the same times. With an [integration](#what-each-integration-records), the adapter records the events for you.

```python
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from agentguard.config import StorageConfig
from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

RUN_ID = UUID("5a7c0000-0000-4000-8000-000000000001")
START = datetime(2026, 1, 31, 12, 0, tzinfo=timezone.utc)
MODEL = {"provider": "example", "name": "example-small"}

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    service = TracingService(storage, TraceRecorder())

    def record(seconds, event_type, step_id=None, **payload):
        service.record_event(
            TraceEvent(
                run_id=RUN_ID,
                step_id=step_id,
                sequence=0,  # Replaced by the recorder.
                event_type=event_type,
                timestamp=START + timedelta(seconds=seconds),
                payload=payload,
            )
        )

    run = AgentRun(id=RUN_ID, agent_name="support", metadata={"framework": "example"})
    run = start_run(run, timestamp=START)
    service.start_run(run)
    record(0, "run_started")

    agent, first, lookup, second, refund = (uuid4() for _ in range(5))
    child = {"parent_step_id": str(agent)}
    record(0, "step_started", agent, name="support", step_kind="agent")

    record(0.1, "llm_started", first, **child, model=MODEL)
    usage = {
        "input_tokens": 1200,
        "output_tokens": 40,
        "input_token_details": {"cache_read": 1000},
    }
    timing = {"duration_seconds": 0.8, "time_to_first_token_seconds": 0.2}
    record(0.9, "llm_completed", first, usage=usage, timing=timing, output="lookup_order(7)")

    record(1, "tool_started", lookup, **child, name="lookup_order", input={"order": 7})
    error = {"type": "TimeoutError", "category": "timeout", "message": "no answer"}
    record(2, "tool_failed", lookup, error=error, handled=True)

    record(2.1, "llm_started", second, **child, model=MODEL)
    record(2.6, "llm_completed", second, output="refund(7)")

    record(2.7, "tool_started", refund, **child, name="refund", input={"order": 7})
    error = {"type": "PermissionError", "message": "limit exceeded"}
    record(3, "tool_failed", refund, error=error)
    record(3.1, "step_failed", agent, error=error)

    service.fail_run(run, timestamp=START + timedelta(seconds=3.2))
    record(3.2, "run_failed", error=error)
```

Run it once. To run it again, delete `agentguard.sqlite` first.

The commands below read the database named by `AGENTGUARD_DATABASE_URL`:

```shell
export AGENTGUARD_DATABASE_URL=agentguard.sqlite      # POSIX shells
$env:AGENTGUARD_DATABASE_URL = "agentguard.sqlite"    # PowerShell
```

## Inspecting a run

```shell
agentguard inspect-run 5a7c0000-0000-4000-8000-000000000001
```

```text
Run 5a7c0000-0000-4000-8000-000000000001
Agent: support
Framework: example
Status: failed
Started: 2026-01-31T12:00:00+00:00
Duration: 3.200 s (derived)
Model tokens: 1200 input, 40 output, 1240 total, 1000 cached input (incomplete: 1 of 2 calls reported usage)

Spans (5), events (12):
  agent support [3.100 s, failed]
    llm [800.0 ms, model example-small, 1240 tokens]
    tool lookup_order [1.000 s, failed]
    llm [500.0 ms, model example-small]
    tool refund [300.0 ms, failed]

Failures:
  Run: PermissionError: limit exceeded
  support: PermissionError: limit exceeded
  support > lookup_order: TimeoutError [timeout]: no answer (recovered)
  support > refund: PermissionError: limit exceeded (origin)
```

The tree shows the kind, name, duration, and total tokens of each span, and its status unless it is `completed`. Failures and inconsistencies are listed only if there are any. Error messages are part of the output if they were stored. In a terminal, long traces are [shortened](cli.md#terminals-pipes-and-files). `--failures` and `--depth` select a part of the tree. `show-trace` lists the stored events instead, and [`export`](export.md) writes everything as JSON.

## Traces and spans

`load_trace` returns a `RunTrace`. `walk()` yields every span with its depth, parents before their children.

```python
from uuid import UUID

from agentguard.config import StorageConfig
from agentguard.observability import load_trace
from agentguard.storage import create_storage_backend

run_id = UUID("5a7c0000-0000-4000-8000-000000000001")
with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    trace = load_trace(storage, run_id)

for depth, span in trace.walk():
    print("  " * depth + f"{span.kind} {span.name}: {span.status}, {span.duration.seconds} s")

(agent,) = trace.children()
print([span.kind.value for span in trace.children(agent)])
```

```text
agent support: failed, 3.1 s
  llm None: completed, 0.8 s
  tool lookup_order: failed, 1.0 s
  llm None: completed, 0.5 s
  tool refund: failed, 0.3 s
['llm', 'tool', 'llm', 'tool']
```

| Attribute of `RunTrace` | Meaning |
| --- | --- |
| `run` | The stored `AgentRun` |
| `spans` | All spans in the order in which they were first observed |
| `issues` | [Inconsistencies](#issues) in the events |
| `event_count`, `started_at`, `ended_at` | Number of events, and their earliest and latest time |
| `error` | The error of the run itself, from its terminal event |
| `framework`, `run_duration`, `trace_duration` | From the run metadata and the times; see [Durations](#durations) |
| `get`, `parent`, `children`, `ancestors`, `walk` | Navigation. `children()` without an argument returns the roots |

A `Span` describes one step. Its fields are listed in the [export schema](export.md#spans), which has the same names. A span does not contain inputs and outputs. They are in the events with the same `step_id`, from `first_sequence` to `last_sequence`.

A value that was not recorded is `None`; it is not guessed.

### Span kinds

| `kind` | Derived from |
| --- | --- |
| `llm` | `llm_*` events |
| `tool` | `tool_*` events |
| `agent`, `handoff`, `guardrail`, `retriever` | `step_*` events with this `step_kind` |
| `step` | All other `step_*` events, such as a LangChain chain or a LangGraph node |

`span.step_kind` keeps the framework's own term, such as `chat_model` or `node`. Other events, such as `agent_message` and `custom`, do not create spans.

### Span status

| `status` | Meaning |
| --- | --- |
| `completed` | A `*_completed` event was recorded |
| `failed` | A `*_failed` event was recorded. `span.handled` is true if the adapter saw that the error was returned to the model |
| `interrupted` | A `*_failed` event marked with `control_flow`: the framework used an exception to pause or redirect, as LangGraph's `interrupt()` does |
| `incomplete` | No end was recorded. If the run is `running`, the span may still be; otherwise its end was not observed |

### Durations

`span.duration` and `trace.run_duration` have `seconds` and a `source`:

| `source` | Meaning |
| --- | --- |
| `measured` | The adapter measured it with a monotonic clock |
| `derived` | The difference of two stored timestamps, which depends on the system clock |

A duration is `None` if the start or end is unknown, or if the clock was set back in between. `run_duration` covers the execution. `trace_duration` is always derived, from the earliest to the latest event.

`span.time_to_first_token_seconds` is measured by the adapter or `None`.

### Issues

Gaps in the events are reported in `trace.issues`, each with a `code` and, where applicable, a `sequence`, `span_id`, and `detail`. The trace is still usable.

| `code` | Meaning |
| --- | --- |
| `missing_start`, `missing_end` | A span has an end but no start (handoffs are exempt, because some are reported as one moment), or the run is over and the span has no end |
| `duplicate_start`, `duplicate_end` | A second start or end of a span; the first one counts |
| `missing_parent`, `parent_cycle` | The parent is not a span of this run, or spans contain each other. The span, or one span of the cycle, becomes a root and keeps its `parent_id` |
| `sequence_gap`, `duplicate_sequence` | Events were lost, for example because a write failed, or conflict |
| `negative_duration` | A span ends before it starts according to its timestamps |
| `missing_run_start`, `missing_run_end` | The first or last event of the run is missing. Cancelled and timed-out runs have no terminal event, and this is not reported. A trace that is loaded in the moment in which its run ends can show `missing_run_end`, because the status is stored first |
| `event_after_run_end` | An event follows the terminal event |

No issue does not prove that everything was observed: what a framework does not report leaves no gap.

## Failures

`diagnose` locates the failed spans of a trace.

```python
from uuid import UUID

from agentguard.config import StorageConfig
from agentguard.observability import diagnose, load_trace
from agentguard.storage import create_storage_backend

run_id = UUID("5a7c0000-0000-4000-8000-000000000001")
with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    report = diagnose(load_trace(storage, run_id))

print("run:", report.error.type, report.category)
for failure in report.failures:
    marks = [name for name in ("origin", "recovered") if getattr(failure, name)]
    print(" > ".join(failure.path), failure.error.type, failure.category, marks)
print("deepest unrecovered:", [failure.name for failure in report.origins])
```

```text
run: PermissionError unclassified
support PermissionError unclassified []
support > lookup_order TimeoutError timeout ['origin', 'recovered']
support > refund PermissionError unclassified ['origin']
deepest unrecovered: ['refund']
```

| Term | Meaning |
| --- | --- |
| `path` | Names of the enclosing spans and the span itself; an unnamed span is given by its kind |
| `recovered` | The execution continued: the error was handled, or an enclosing span or the run completed. This covers successful retries and fallbacks |
| `origin` | No direct child failed without being handled, so this is the deepest place where the failure was observed. It is not a statement about the root cause |
| `report.origins` | Failures that are an origin and not recovered |
| `report.incomplete` | IDs of the spans without an end in a failed, cancelled, or timed-out run. If no span failed, they show where it stopped |

Interrupted spans are not failures. When a run of the OpenAI Agents SDK is cancelled, the SDK ends the agent without an error, so a tool that was cancelled inside it is shown as recovered.

### Error categories

The category is one of `timeout`, `cancelled`, `rate_limit`, `authentication`, `connection`, `limit_exceeded`, `guardrail`, `invalid_output`, and `unclassified`. The adapter sets it from the class of the exception, for a fixed list of classes from Python, `httpx`, `openai`, `anthropic`, `langchain-core`, `langgraph`, and `agents`, including their subclasses. The list is in [`errors.py`](../src/agentguard/integrations/errors.py).

Everything else is `unclassified`, as is an error recorded without its class. `unclassified` therefore means only that AgentGuard does not know the class. Messages are never interpreted.

## What each integration records

Checked with `langchain-core` 1.9.5, LangGraph 0.6.11, and `openai-agents` 0.30.0. "When reported" depends on the model and its client. A LangGraph graph can also be observed with the LangChain adapter; the first column then applies, and the graph's nodes are `step` spans with parents and durations.

| | [LangChain](integrations/langchain.md) | [LangGraph](integrations/langgraph.md) | [OpenAI Agents SDK](integrations/openai-agents.md) |
| --- | --- | --- | --- |
| Span kinds | `llm`, `tool`, `retriever`, `step` | `step` for finished nodes, only with stream mode `updates` | `agent`, `llm`, `tool`, `handoff`, `guardrail`, `step` |
| Parents | Yes | No | Yes; fewer with SDK tracing disabled |
| Run duration | Measured | Measured | Measured |
| Span durations | Measured | Unknown | Derived |
| Time to first token | Streamed model calls | No | No |
| Token usage | When reported | No | When reported; a usage of only zeros is treated as unknown |
| Cached input, cache write, and reasoning tokens | When reported | No | When reported; zero can also mean not reported |
| Results from a cache marked | Model calls | Nodes | No |
| Model | Name and provider, when reported | No | Name only, when reported |
| Estimated cost | With [your prices](metrics.md#cost), if name and tokens are known | No | With your prices, if name and tokens are known |
| Provider-reported cost | No | No | No |
| Failed spans | Yes | No, only the run fails | Yes, but a failed model call stays `incomplete` if the model does not report it on a span. Without SDK tracing, all failed spans stay `incomplete` or appear `completed` |
| Error category | Spans and run | Run | Run; failed spans are `unclassified` |
| Error messages | Unless `capture_io=False` | No, the type only | Unless `capture_io=False` |
| Handled tool errors marked | If the tool was called with a tool call ID | No | Yes, with SDK tracing |
| Interrupts | `interrupted` span for a LangGraph interrupt | `custom` event without a span | No span; `interrupted: true` on `run_completed` |

Because the LangGraph adapter does not see model or tool calls, a trace without `llm` spans does not mean that no model was called.
