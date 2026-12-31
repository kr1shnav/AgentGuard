# Dashboard Architecture

Status: design reference for `agentguard.dashboard`.

The dashboard is an optional, local, read-only view of an AgentGuard database: runs, traces, metrics, failures, and evaluations. It derives nothing itself. Storage answers queries, `agentguard.observability` derives traces and figures, and `agentguard.evaluation` compares evaluations; the dashboard selects, limits, and presents.

```mermaid
flowchart LR
 B[Browser: ES modules] -- GET /api --> A[agentguard.dashboard: FastAPI]
 A --> O[observability: trace, metrics, failures]
 A --> E[evaluation: store, comparison]
 O --> S[storage: queries, statistics, events]
 S --> D[(SQLite, opened read-only)]
 E --> D
```

## Technology

| Part | Choice | Reason |
| --- | --- | --- |
| API | FastAPI with uvicorn, in the extra `agentguard[dashboard]` | Validates input with the Pydantic models that the project already uses. FastAPI was a core dependency without any use and moved to the extra, so the SDK and CLI became smaller |
| Frontend | Plain ES modules, CSS, and SVG, shipped in the Python package | No build step, no second package manager, and no third-party code in the browser. A checkout and a wheel run the same files |
| Charts | A small module that draws SVG | The needed forms are columns, bars, and a line. A library would be larger than the rest of the frontend |
| Frontend tests | `node --test`, and a headless browser driven by Node | Needs Node only for development |

Rejected:

- **React with TypeScript and Vite.** It has the better component model, but needs a lockfile with several hundred packages, a build before every release, and built files in the wheel. The dashboard has five pages and little shared state. If it grows to editing or live collaboration, this decision should be revisited; the API does not depend on it.
- **Pages rendered by the server.** Large traces need rows loaded on demand, which would require scripts anyway.
- **A separate service or database.** There is one process, started by `agentguard dashboard`, and it stores nothing.

## Packages

| Module | Responsibility |
| --- | --- |
| `dashboard/_database.py` | Opens an existing database read-only, and tells what it contains |
| `dashboard/_traces.py` | Bounded cache of derived traces |
| `dashboard/_views.py` | Response models, and conversion to them without content |
| `dashboard/_routes_*.py` | Endpoints: validation, paging, errors |
| `dashboard/_security.py` | Allowed hosts, response headers |
| `dashboard/app.py` | `create_app(...)` |
| `dashboard/static/` | Frontend |

The CLI imports the package only when `agentguard dashboard` runs. Nothing imports the dashboard except the CLI.

### Additions to other packages

- `storage`: `run_statistics(query)` counts matching runs by status, framework, and day, and adds up durations, in SQL. `event_position(run_id)` returns the number of events and the highest sequence. Both belong to a new optional protocol, `StatisticsStorage`, so existing backends stay valid. `read_only_url(database)` returns a URL with which the existing backends open a file without write access.
- `observability`: the function that removes content for the export becomes public as `without_content(run_or_event)`, so there is one list of descriptive fields.
- `evaluation`: `page_cases(...)` returns one page of cases with their total, and `find_run(run_id)` the evaluated cases of a run.

## Data access

- The file must exist and have the tables of AgentGuard. The dashboard creates no file, directory, table, or index, and any write is refused by SQLite (`mode=ro`). In WAL mode SQLite itself may create its `-shm` and `-wal` files.
- A database without evaluation tables has no evaluations; that is not an error. The tables can appear while the dashboard runs.
- Every list is paged. Events are paged by sequence, everything else by offset.
- Endpoints are synchronous functions, which FastAPI runs in threads. SQLite readers do not block a writer for longer than one query.

### Figures over many runs

| Figures | Source | Cost |
| --- | --- | --- |
| Counts, success rate, duration, days, frameworks | One SQL aggregation over **all** matching runs | About 55 ms for 5,000 runs |
| Tokens, cost, latency of models and tools | `compute_metrics` for the **latest** matching runs, 50 by default and at most 200 | About 4 ms per run of 20 events |

A sum over JSON payloads in SQL would be faster but wrong: nested calls would count twice and cached answers would count at all. The second group therefore covers a sample, and the response and the page say which one. Runs with more than 5,000 events are left out of it and counted.

The success rate is `completed / (completed + failed + timed_out)`. Cancelled and unfinished runs are not part of it. Durations in the first group are the time between the stored start and end of a run (`derived`); a run page prefers the time measured by the adapter (`measured`).

### Large traces

Deriving a trace of 100,000 events takes about 9 s and 250 MB. Therefore:

- Pages of events do not need a trace and take about 10 ms at any position.
- Spans are pages of one walk, parents before children, with their depth. The trace is cached. A cached trace is used only if the run row, the number of events, and the highest sequence are unchanged; the highest sequence alone would miss events that are stored late. The cache holds at most 200,000 spans, and one run is derived once at a time.
- A page of spans carries the `version` of its trace. A request for the next page repeats it and gets the status 409 if the trace has changed, so pages of different states are not mixed.
- Above 100,000 events no trace is derived. The run page says so and still offers the events.

## Content

Prompts, answers, tool data, error messages, and custom metadata are *content*. The default responses do not contain it: runs and events are reduced to the same descriptive fields as an export with `--no-content`, **before** a trace is derived from them. Evaluations omit `expected`, `actual`, `details`, `target_error_text`, the metadata, and the configuration of evaluators, which can quote forbidden patterns or the instructions of a judge.

Content is returned only by the endpoints that end with `/content`, for one item each. They require the header `X-AgentGuard-Reveal: 1`, which the frontend sends when the user presses *Show content*. The header is no password. It keeps content out of prefetching, copied links, and requests that another website can cause. Values under names such as `api_key` are redacted. `--no-content` disables these endpoints.

## Security

The dashboard has **no authentication**. It listens on `127.0.0.1` only and has no option to change this. The measures and their limits are described in [Dashboard security](dashboard-security.md).

## Frontend

The page is one HTML file. The address after `#` selects the page and holds its filters, so links and the back button work. Modules without DOM access (formatting, address state, tree, scales) are separate and tested with Node. Everything stored is inserted as text, never as HTML.

Unknown values are shown as "Unknown" or "Not recorded" with a reason, never as zero.

## API contract

[Dashboard API](dashboard-api.md) describes the endpoints.
