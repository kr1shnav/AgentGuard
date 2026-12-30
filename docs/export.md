# Exporting Traces

An export contains one run with everything derived from it, for use in other tools or for reading it back later. The examples use the [example run](tracing.md#example-run) and the [example prices](metrics.md#estimated-cost).

```shell
agentguard export 5a7c0000-0000-4000-8000-000000000001 --output trace.json --pricing prices.json
agentguard export 5a7c0000-0000-4000-8000-000000000001 --output trace.jsonl --format jsonl
agentguard export 5a7c0000-0000-4000-8000-000000000001 --no-content --no-events
```

| Option | Meaning |
| --- | --- |
| `--output FILE`, `-o` | Write to a file instead of standard output. The file is written completely or not at all |
| `--force` | Replace an existing file |
| `--format json\|jsonl` | See [Formats](#formats); default `json` |
| `--no-events` | Leave out the events |
| `--no-content` | Leave out inputs, outputs, and messages; see [Leaving out content](#leaving-out-content) |
| `--pricing FILE` | Estimate the cost with [your prices](metrics.md#estimated-cost) |

**An export contains prompts, answers, tool data, and error messages if they were stored.** Review it, or use `--no-content`, before you share it.

## Python

```python
from pathlib import Path
from uuid import UUID

from agentguard.config import StorageConfig
from agentguard.observability import read_trace, write_trace
from agentguard.storage import create_storage_backend

run_id = UUID("5a7c0000-0000-4000-8000-000000000001")
path = Path("trace.jsonl")
with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    with path.open("w", encoding="utf-8") as output:
        write_trace(storage, run_id, output, format="jsonl", include_content=False)

with path.open(encoding="utf-8") as source:
    exported = read_trace(source)

print(exported.run.agent_name, len(exported.events), exported.has_content)
print([span.name for span in exported.trace().spans])
```

```text
support 12 False
['support', None, 'lookup_order', None, 'refund']
```

`write_trace` accepts any text stream, and also `include_events` and `pricing`.

`read_trace` recognises both formats. It returns an `ExportedTrace` with `run`, `events` (`None` if they were left out), and `has_content`. `trace()` derives the trace again from the events and needs them. Use it with [`compute_metrics`](metrics.md) and [`diagnose`](tracing.md#failures). The derived records in the file are ignored, so a trace is always the result of the installed version.

An export that is truncated, has another schema or version, or has the wrong number of events raises `ExportError`. Reading does not import the run into a database; there is no command for that.

## Formats

`json` is one document. `jsonl` has one record per line and is better for long traces, because a consumer can process it line by line. Both have the same records.

```json
{
  "schema": "agentguard.trace",
  "version": 1,
  "includes_events": true,
  "includes_content": true,
  "run": {},
  "trace": {},
  "metrics": {},
  "failures": {},
  "issues": [],
  "spans": [],
  "events": []
}
```

In `jsonl`, each line has a `record` that names its type. The first line is the header, and all others have their content in `data`, except for the last, which marks a complete export:

```text
{"record":"header","schema":"agentguard.trace","version":1,"includes_events":true,"includes_content":true}
{"record":"run","data":{...}}
{"record":"trace","data":{...}}
{"record":"metrics","data":{...}}
{"record":"failures","data":{...}}
{"record":"issue","data":{...}}     (one line per issue)
{"record":"span","data":{...}}      (one line per span)
{"record":"event","data":{...}}     (one line per event)
{"record":"end"}
```

A consumer needs no AgentGuard:

```python
import json

with open("trace.jsonl", encoding="utf-8") as lines:
    records = [json.loads(line) for line in lines]

assert records[-1] == {"record": "end"}, "incomplete export"
for record in records:
    if record["record"] == "span" and record["data"]["status"] == "failed":
        print(record["data"]["name"], record["data"]["error"]["type"])
```

```text
support PermissionError
lookup_order TimeoutError
refund PermissionError
```

## Schema

Text is ASCII with JSON escapes. IDs are UUIDs, times are ISO 8601 with an offset, and unknown values are `null`. Numbers that JSON does not have, such as NaN in a payload, become `null`.

`run` and `events` are authoritative. Everything else is derived from them and included for consumers without AgentGuard.

### Header

| Field | Content |
| --- | --- |
| `schema` | `"agentguard.trace"` |
| `version` | `1` |
| `includes_events`, `includes_content` | Whether events and content are part of the export |

`read_trace` accepts version 1 only. It ignores fields and record types that it does not know. There has been no other version yet.

### Run

| Field | Content |
| --- | --- |
| `id`, `agent_name`, `status` | Identity and outcome |
| `started_at`, `finished_at` | Stored times |
| `metadata` | Run metadata, such as `framework`, `timing`, and `observation` |

### Trace

| Field | Content |
| --- | --- |
| `framework` | From the run metadata |
| `event_count` | Number of events of the run, also without `events` |
| `started_at`, `ended_at` | Earliest and latest event time |
| `run_duration`, `trace_duration` | `seconds` and `source`; see [Durations](tracing.md#durations) |

### Metrics

The fields of [`RunMetrics`](metrics.md#fields). Costs are estimated only with `--pricing`.

### Failures

| Field | Content |
| --- | --- |
| `run_id`, `status` | From the run |
| `error`, `category` | Error of the run, with `type`, `message`, and `category`; the second is `null` unless the run failed |
| `failures` | The failed spans, see below |
| `incomplete` | IDs of spans without an end in a failed, cancelled, or timed-out run |

Each entry of `failures` has `span_id`, `parent_id`, `kind`, `name`, `agent`, `framework`, `path`, `error`, `category`, `handled`, `recovered`, `origin`, `sequence` (of the span's last event), and `failed_at`. See [Failures](tracing.md#failures).

### Issues

`code`, `sequence`, `span_id`, and `detail`; see [Issues](tracing.md#issues).

### Spans

| Field | Content |
| --- | --- |
| `id`, `parent_id` | `id` is the `step_id` of the events, or the event ID for a span known from one event without a step. `parent_id` is as recorded, even if there is no such span |
| `kind`, `step_kind` | [Kind](tracing.md#span-kinds), and the framework's own term |
| `name`, `agent`, `framework` | Name of the operation, the agent that performed it, and the framework |
| `status` | See [Span status](tracing.md#span-status) |
| `started_at`, `ended_at` | Times of the start and end events |
| `duration` | `seconds` and `source` |
| `time_to_first_token_seconds` | Measured by the integration |
| `model` | `name` and `provider` |
| `usage` | [Token counts](metrics.md#tokens) |
| `reported_cost` | `amount`, a string, and `currency`; see [Provider-reported cost](metrics.md#provider-reported-cost) |
| `error` | `type`, `message`, and `category` as recorded |
| `handled`, `cached` | The error did not end the execution; the result came from a cache |
| `first_sequence`, `last_sequence`, `event_count` | Which events belong to the span, together with the step ID |
| `attributes` | The payload keys `source`, `tool_call_id`, `handoff`, `guardrail`, `agent_config`, and `tags`, if recorded |

### Events

The stored events in sequence order: `id`, `run_id`, `step_id`, `sequence`, `event_type`, `timestamp`, and `payload`. The payload keys are described in the [observability architecture](observability-architecture.md#payload-conventions).

## Leaving out content

With `--no-content`, only the following remains. Everything else in payloads and metadata is left out, including keys that an integration may add later.

| Part | What remains |
| --- | --- |
| Run | `id`, `agent_name`, `status`, times, and `framework` and `timing` of the metadata |
| Event | All fields except the payload |
| Payload | `name`, `step_kind`, `parent_step_id`, `agent`, `model` (`name`, `provider`), `usage` (numbers), `cost`, `timing`, `error` (`type`, `category`), `source.framework`, `guardrail.triggered`, `cached`, `handled`, `control_flow` |

Derived records are computed from the reduced events. So error messages are missing from spans and failures, and `attributes` contains at most `source.framework` and `guardrail.triggered`: tool call IDs, handoffs, agent configurations, and tags are gone. Metrics are the same as with content.

**Names remain**: those of agents, tools, models, nodes, and custom events. Do not put personal or secret data in names.

`--no-events` leaves out the events, but spans, failures, and issues still describe the run, including error messages. The two options are independent.

This limits the export only. To keep content out of the database, use `capture_io=False` of the [LangChain](integrations/langchain.md#sensitive-data) or [OpenAI Agents SDK](integrations/openai-agents.md#sensitive-data) adapter. The LangGraph adapter has no such option.

## Large and running traces

Writing reads the events twice, in batches, and does not keep them. Memory grows with the number of spans. A [backend without batches](querying.md#other-storage-backends) returns all events at once. Reading with `read_trace` keeps all events in memory in both formats.

A run can be exported while it is `running`. Events recorded during the export are left out.

## OpenTelemetry

The formats are AgentGuard's own. They are not compatible with OpenTelemetry, and there is no OpenTelemetry exporter.
