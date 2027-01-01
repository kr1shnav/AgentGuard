# Finding Runs

`agentguard list-runs` and `query_runs` select stored runs by status, time, failures, tools, models, and more. The examples read the [example run](tracing.md#example-run).

## Command line

```shell
agentguard list-runs --failures --tool refund
```

```text
Run ID 5a7c0000-0000-4000-8000-000000000001 | Agent support | Status failed | Started 2026-01-31T12:00:00+00:00
Runs 1-1 of 1
```

| Option | Selects runs |
| --- | --- |
| `--status STATUS` | With this status: `pending`, `running`, `completed`, `failed`, `cancelled`, or `timed_out` |
| `--framework NAME` | Recorded with this integration: `langchain`, `langgraph`, or `openai-agents` |
| `--agent NAME`, `--agent-contains TEXT` | With exactly this agent name, or with this text in it |
| `--since TIME`, `--until TIME` | Started at or after, or before, an ISO 8601 date or time |
| `--min-duration SECONDS`, `--max-duration SECONDS` | With a duration in this range, bounds included |
| `--failures`, `--no-failures` | With or without a failure; see [below](#filters) |
| `--tool NAME`, `--model NAME` | In which this tool or model was called |
| `--metadata KEY=VALUE` | With this value in the run metadata |

`--status`, `--framework`, and `--metadata` can be repeated. Sort with `--sort started_at|duration|agent_name|status` and `--ascending`, page with `--limit` and `--offset`, and print JSON with `--json`.

Without any option, `list-runs` lists all runs in the order of their IDs. With any option, including `--json` and `--table`, it lists one page: 50 runs, newest first, unless you say otherwise.

```shell
agentguard list-runs --since 2026-01-31 --until 2026-02-01T00:00:00+01:00
agentguard list-runs --metadata framework=example --sort duration --limit 10 --json
```

`--table` prints a table with short IDs and durations. Other commands accept these [short IDs](cli.md#naming-runs-and-evaluations).

`run-stats` has the same filters, and summarises the runs instead of listing them:

```shell
agentguard run-stats --failures --tool refund
```

```text
Runs: 1
Status: 1 failed
Success rate: 0.0%
Duration: mean 3.200 s, shortest 3.200 s, longest 3.200 s
```

## Python

```python
from datetime import datetime, timezone

from agentguard.config import StorageConfig
from agentguard.storage import RunQuery, create_storage_backend

query = RunQuery(
    statuses=["failed"],
    started_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
    model_name="example-small",
    sort_by="duration",
    limit=20,
)
with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    page = storage.query_runs(query)

print(page.total, page.has_more)
for run in page.runs:
    print(run.agent_name, run.status, run.finished_at - run.started_at)
```

```text
1 False
support failed 0:00:03.200000
```

`query_runs` returns a `RunPage` with `runs`, the `total` number of matches, `limit`, `offset`, and `has_more`. The runs are `AgentRun` objects without events; use [`load_trace`](tracing.md#traces-and-spans) for details.

### Filters

A run must match every filter that is set. An invalid query raises `pydantic.ValidationError`.

| Field of `RunQuery` | Matches |
| --- | --- |
| `statuses` | Any of these statuses |
| `frameworks` | Any of these values of `framework` in the metadata |
| `agent_name` | The exact name |
| `agent_name_contains` | A literal part of the name. The case of ASCII letters is ignored |
| `started_from`, `started_before` | Start time, the first inclusive and the second exclusive. Both need a time zone |
| `min_duration`, `max_duration` | Seconds, inclusive |
| `has_failures` | `True`: the run is `failed` or `timed_out`, or any model call, tool, or step in it failed, even if the error was handled. `False`: all others |
| `tool_name`, `model_name` | An exact name in at least one tool or model event |
| `metadata` | All these values of top-level metadata keys |
| `sort_by`, `descending` | `started_at` (default), `duration`, `agent_name`, or `status`; descending by default |
| `limit`, `offset` | Page size from 1 to 1000, 50 by default, and the number of runs to skip |

**Times** are compared as instants to the microsecond, whatever their UTC offsets are. On the command line a time without an offset is UTC, and a date is its midnight. Runs without a start never match a time filter.

**Duration** is `finished_at - started_at`. It can differ slightly from the measured duration shown by `metrics`. Runs without both times never match a duration filter.

**Metadata** values are compared with their type. `1` equals `1.0`, but not `"1"` or `true`. `None` matches a stored null, not a missing key. Only text, numbers, booleans, and null can be compared, not nested values. On the command line `true`, `false`, `null`, and numbers have their JSON type, and everything else is text; write `'build="7"'` for the text `7`. The bundled integrations store only `framework`, `framework_version` (not LangGraph), and nested objects in the metadata; other keys come from runs that you create yourself.

**Failures** do not include exceptions that a framework used for control flow, such as a LangGraph interrupt seen by the LangChain adapter. A cancelled run counts only if something in it failed. With LangChain and the OpenAI Agents SDK that includes the operations that the cancellation ended.

**Tools and models** can only be found if the integration records them. The LangGraph adapter does not; see the [table](tracing.md#what-each-integration-records).

### Order and pages

The order is always total: runs with equal values are ordered by ID, and runs without a start or duration come last in both directions. The page and its total describe the same state of the database.

```python
from agentguard.config import StorageConfig
from agentguard.storage import RunQuery, create_storage_backend

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    offset, more = 0, True
    while more:
        page = storage.query_runs(RunQuery(limit=100, offset=offset, descending=False))
        for run in page.runs:
            print(run.id)
        offset += len(page.runs)
        more = page.has_more
```

```text
5a7c0000-0000-4000-8000-000000000001
```

Pages are separate queries. If runs are added or deleted between them, a run can be repeated or skipped. When listing newest first while runs are recorded, set `started_before` to a fixed time.

### Reading events in batches

`iter_events(run_id, after_sequence=-1, batch_size=500)` iterates over the events of a run without loading all of them at once, unlike `get_events`. The database is not locked between batches, so events recorded meanwhile can be included. If the run is deleted meanwhile, `StorageNotFoundError` is raised.

## Other storage backends

`query_runs` and `iter_events` belong to the protocol `QueryableStorage`, an optional extension of `StorageBackend`. A backend with only the methods of `StorageBackend` remains valid: traces, metrics, and exports work with it, but read all events of a run at once. Check before querying:

```python
from agentguard.config import StorageConfig
from agentguard.storage import QueryableStorage, create_storage_backend

with create_storage_backend(StorageConfig("agentguard.sqlite")) as storage:
    print(isinstance(storage, QueryableStorage))
```

```text
True
```

`list-runs` with options needs a queryable backend, and `run-stats` one with the protocol `StatisticsStorage`. The bundled SQLite backend is both.

## Speed and indexes

SQLite has two indexes for queries: one on the start time, and one on the runs of failed events. They are created when a database is opened. If that is not possible at once, because the database is read-only or being written to, it is used without them, and the next opening tries again. No table or column is changed.

This table was measured with `python scripts/benchmark_observability.py --runs 50000 --events 3`: 50,000 runs with 3 events each, 149 MB, one page of 50 runs, best of three, in milliseconds.

| Query | Without indexes | With indexes |
| --- | ---: | ---: |
| Newest runs | 101 | 4.5 |
| Started in the last day | 133 | 1.2 |
| Agent name | 24 | 12 |
| Part of the agent name | 26 | 13 |
| Status | 27 | 11 |
| Framework | 113 | 41 |
| Metadata value | 97 | 78 |
| Minimum duration | 270 | 165 |
| Sorted by duration | 141 | 140 |
| Sorted by agent name | 16 | 16 |
| Sorted by status | 15 | 16 |
| With failures | 744 | 28 |
| Without failures | 871 | 29 |
| Tool | 893 | 437 |
| Model | 917 | 439 |
| Agent name, with failures | 43 | 27 |
| Tool, started in the last day | 170 | 23 |

These are figures from one machine (AMD processor, Windows 11, Python 3.14, SQLite 3.53). Yours will differ; run the script to compare. Creating the indexes took 0.3 s and added 2.7 MB.

Filters without an index of their own examine every run, and those for tools and models also the events. They still gain from the first index, which returns the runs in the default order without sorting them. Narrowing the start time makes them faster.

## Limitations

- Token counts, costs, and measured durations are derived or stored as nested values, so they cannot be filtered or sorted by.
- There is no search in inputs, outputs, or error messages, and no filter by error type or category.
- Filters are combined with "and" only.
- A large `offset` is slower than a small one, because the skipped runs are read.
