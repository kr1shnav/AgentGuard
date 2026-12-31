# Dashboard API

`agentguard dashboard` serves this API next to the pages of the [dashboard](dashboard.md). It is read-only and meant for the dashboard; it can change between versions. `GET /api/openapi.json` returns the generated OpenAPI description.

## Conventions

- Every endpoint is a `GET` below `/api` and returns a JSON object.
- Times are ISO 8601 with an offset, durations are seconds, and days are in UTC.
- A value that is not known is `null`. It is never zero. Amounts of money are decimal strings.
- Lists are paged with `limit` and `offset` and return `items`, `total`, `limit`, and `offset`. Events are paged by sequence instead.
- Unknown query parameters are ignored; invalid values are refused.
- Inputs, outputs, error messages, and custom metadata are only returned by the endpoints under [Content](#content). The other responses say with `has_hidden_content` whether something was left out of an event or a case.

### Errors

```json
{"error": {"code": "not_found", "message": "run 7d0e... is not stored"}}
```

| Status | Code | Meaning |
| --- | --- | --- |
| 400 | `invalid_host` | The request was not addressed to the local server |
| 403 | `forbidden` | Request from another website, content without the header, or content disabled |
| 404 | `not_found` | No such run, span, event, evaluation, case, or path |
| 405 | `method_not_allowed` | Not a `GET` or `HEAD` request |
| 409 | `trace_changed` | The trace changed between two pages; start again without `version` |
| 413 | `too_large` | Too many events or cases to be processed at once |
| 422 | `invalid_request` | An invalid parameter. `message` names it without repeating its value |
| 500 | `internal` | Unreadable data or a defect. Details are in the log of the server |
| 503 | `unavailable` | The database is locked or cannot be read; trying again can help |

## Run filters

`/api/summary`, `/api/metrics`, and `/api/runs` accept the same filters. They have the meaning of the [run queries](querying.md).

| Parameter | Meaning |
| --- | --- |
| `status` | Status, repeatable |
| `framework` | Framework, repeatable |
| `agent` | Part of the agent name |
| `since`, `until` | Earliest start, and start before this time |
| `min_duration`, `max_duration` | Seconds |
| `failures` | `true` for runs that failed or contain a failed operation, `false` for the others |
| `tool`, `model` | Exact name of a tool or model that was called |

Filters for custom metadata are not offered, because they would reveal hidden values.

## Endpoints

### `GET /api/info`

`version`, `database` (file name without its directory), `content_enabled`, `has_evaluations`, `pricing` (`currency`, `source`, `updated`, or `null` without `--pricing`), and `limits` (`trace_events`, `sample_runs`, `sample_events`, `comparison_cases`).

### `GET /api/summary`

Figures of **all** matching runs:

- `total`, and `by_status` with every status: `pending`, `running`, `completed`, `failed`, `cancelled`, `timed_out`.
- `success_rate`: `completed / (completed + failed + timed_out)`, or `null` without such a run.
- `duration`: `known` runs, `mean_seconds`, `min_seconds`, `max_seconds` of the time between the stored start and end.
- `frameworks`: list of `name` (`null` if not recorded), `runs`, `completed`, `failed` (including timed out), most frequent first.
- `days`: list of `day`, `runs`, `completed`, `failed` (including timed out), `other`, `mean_duration_seconds`, in order, without empty days. At most the latest 366; `days_omitted` counts the others. `without_start` counts runs without a start.

### `GET /api/metrics`

Figures that are derived from the events of the latest matching runs. `runs` (1 to 200, default 50) sets how many.

- `matching_runs`, `sampled_runs`, and `skipped_large_runs`.
- `tokens`: `runs_with_usage`, `runs_complete`, `input_tokens`, `output_tokens`, `total_tokens`. The sums cover the known counts.
- `estimated_cost`: `amount`, `currency`, `runs_estimated`, `runs_complete`. `amount` is `null` without prices.
- `reported_cost`: list of `currency`, `amount`, `runs`. These are costs that a provider reported. They are an alternative to the estimate, not a part of it.
- `models`: list of `provider`, `name`, `calls`, `failed`, `cached`, `latency`, `time_to_first_token`, `total_tokens`, `estimated_cost`.
- `tools`: list of `name`, `calls`, `failed`, `latency`.
- `runs`: one item for each sampled run, the latest first: `id`, `agent_name`, `status`, `started_at`, `duration`, `input_tokens`, `output_tokens`, `total_tokens`, `tokens_complete`, `estimated_cost`, `cost_complete`.

`latency` and `time_to_first_token` are `null` or have `known`, `measured`, `mean_seconds`, `min_seconds`, and `max_seconds`. `measured` counts the durations that an adapter measured; the others are derived from timestamps. A `duration` is `null` or has `seconds` and `source`, which is `measured` or `derived`.

### `GET /api/runs`

Also accepts `sort` (`started_at`, `duration`, `agent_name`, `status`), `descending` (default `true`), `limit` (1 to 200, default 50), and `offset`. An item has `id`, `agent_name`, `status`, `framework`, `started_at`, `finished_at`, and `duration`.

### `GET /api/runs/{run_id}`

- `run`: like an item above, with `has_hidden_metadata`.
- `event_count`, and `trace_available`. It is `false` for a run with too many events; the following fields are then `null`.
- `version` of the trace, and `span_count`.
- `trace_duration`, `metrics` (the [run metrics](metrics.md) as printed by `agentguard metrics --json`), and `agents` (names in the order of their appearance).
- `failures`: `error`, `category`, and `items` with `span_id`, `kind`, `name`, `agent`, `path`, `error_type`, `category`, `handled`, `recovered`, `origin`, `sequence`, and `failed_at`. At most 100; `total` counts all.
- `issues`: `code` and `count` for each kind of [inconsistency](tracing.md) in the trace.

### `GET /api/runs/{run_id}/spans`

A page of the walk through the span tree, parents before children. Parameters: `kind` and `status` (repeatable), `limit` (1 to 500, default 200), `offset`, and `version` of the previous page. Returns `version`, `trace_started_at`, `trace_ended_at`, `items`, `total`, `limit`, and `offset`.

An item has `id`, `parent_id` (`null` for a root, also if its recorded parent does not exist), `depth`, `child_count`, `kind`, `step_kind`, `name`, `agent`, `status`, `started_at`, `ended_at`, `duration`, `time_to_first_token_seconds`, `model` (`name`, `provider`), `usage`, `reported_cost`, `estimated_cost`, `error_type`, `error_category`, `handled`, `cached`, `first_sequence`, `last_sequence`, and `event_count`.

### `GET /api/runs/{run_id}/events`

Events in the order of their sequence. Parameters: `after` (sequence, default from the start), `limit` (1 to 500, default 100), and `span_id` for the events of one span. Returns `items` and `next_after`, which is `null` at the end. An item has `id`, `sequence`, `type`, `timestamp`, `step_id`, `data` (the descriptive fields), and `has_hidden_content`.

### `GET /api/runs/{run_id}/evaluations`

`items` with the evaluated cases of this run, the latest first and at most 50: `evaluation_id`, `evaluation_name`, `started_at`, `case_id`, `position`, and `status`.

### `GET /api/evaluations`

Parameters: `name` (exact), `limit` (1 to 200, default 50), and `offset`. An item has `id`, `name`, `started_at`, `finished_at`, `is_complete`, `baselines` (names), `dataset` (`name`, `version`, `fingerprint`, `cases`), `cases` (`total`, `passed`, `failed`, `error`, `inconclusive`, `pass_rate`), and `scores` (the [aggregates](datasets.md)). The response also has `baselines`, a map of all names to evaluation IDs.

### `GET /api/evaluations/{evaluation_id}`

Like an item above, with `evaluators` (`name`, `version`, `origin`, `fingerprint`), `duration_seconds`, `total_tokens`, `estimated_cost`, `judge`, `pricing`, `environment`, `includes_content`, and `has_hidden_metadata`.

### `GET /api/evaluations/{evaluation_id}/cases`

Parameters: `status` (repeatable), `limit` (1 to 200, default 50), and `offset`. An item has `position`, `status`, `has_hidden_content`, `result`, and `scores` as in `agentguard show-evaluation --json`, without content.

### `GET /api/evaluations/{evaluation_id}/comparison`

`baseline` is the name of a baseline or an evaluation ID. Returns the [comparison](regression-testing.md) with the default tolerances: `verdict`, `has_regressions`, `is_conclusive`, `compared_cases`, `baseline` and `current` (`id`, `name`, `started_at`), `issues`, `metrics`, and `cases`. At most 500 cases; `cases_total` counts all. Evaluations with more than 5,000 cases are refused; use `agentguard compare` for them.

## Content

These endpoints need the header `X-AgentGuard-Reveal: 1`, and are disabled by `--no-content`. Values under names that suggest a credential, such as `api_key`, are replaced. Credentials inside of texts are not recognised.

| Endpoint | Returns |
| --- | --- |
| `GET /api/runs/{run_id}/content` | `metadata` and `error` of the run |
| `GET /api/runs/{run_id}/events/{sequence}/content` | `payload` of the event, or `null` and `too_large: true` above 5 MB |
| `GET /api/evaluations/{evaluation_id}/content` | `metadata`, `dataset_metadata`, and `evaluators` with their configuration |
| `GET /api/evaluations/{evaluation_id}/cases/{position}/content` | The complete `case` |
