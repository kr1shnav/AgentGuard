# AgentGuard

AgentGuard is an integration-first framework for tracing, testing, and evaluating AI agent execution. It helps developers understand agent behaviour, inspect execution traces, and improve the reliability of agentic applications.

## Status

AgentGuard is in early development. Available now:

- Execution tracing with ordered run, step, model, and tool events
- Local trace storage in SQLite, synchronous or [asynchronous](docs/async-persistence.md)
- [Traces](docs/tracing.md) derived from the events: a tree of agents, model calls, tools, and other steps, with durations and located failures
- [Metrics](docs/metrics.md): timing, token usage, and cost estimates from prices that you supply
- [Queries](docs/querying.md) for stored runs, and [export](docs/export.md) as JSON and JSON Lines
- A CLI for all of these
- Optional LangChain, LangGraph, and OpenAI Agents SDK integrations

Test definitions, behaviour assertions, evaluation, regression comparison, and the dashboard are planned and not implemented yet.

## Framework integrations

Integrations are optional and record agent executions through the same tracing and storage layer. How much detail a trace has [depends on the framework](docs/tracing.md#what-each-integration-records).

| Framework | Extra | Supported versions | Guide |
| --- | --- | --- | --- |
| LangChain | `agentguard[langchain]` | `langchain-core>=1.7.5,<2.0` | [LangChain](docs/integrations/langchain.md) |
| LangGraph | `agentguard[langgraph]` | `0.6.11` | [LangGraph](docs/integrations/langgraph.md) |
| OpenAI Agents SDK | `agentguard[openai-agents]` | `openai-agents>=0.28,<0.31` | [OpenAI Agents SDK](docs/integrations/openai-agents.md) |

## Installation

AgentGuard requires Python 3.11 or later and uses [uv](https://docs.astral.sh/uv/). In a checkout of this repository, install it with the integrations you need:

```shell
uv sync --extra langchain --extra langgraph --extra openai-agents
```

## Inspecting traces

```shell
uv run agentguard list-runs
uv run agentguard list-runs --failures --since 2026-01-01
uv run agentguard inspect-run RUN_ID
uv run agentguard metrics RUN_ID
uv run agentguard export RUN_ID --output trace.json
uv run agentguard show-run RUN_ID
uv run agentguard show-trace RUN_ID
```

`inspect-run` shows the spans and failures of a run, and `show-trace` its stored events. An export contains prompts, answers, and tool data unless you add `--no-content`.

The CLI reads `~/.agentguard/agentguard.sqlite` by default. Set `AGENTGUARD_DATABASE_URL`, or pass `--database-url PATH` before the command, to use another database.

## Asynchronous applications

`AsyncTracingService` and `create_async_storage_backend` store traces without blocking the event loop. They need no additional packages, use the same database file, and work with all three integrations. Writes are repeated for a limited time while the database is locked.

Delivery is not exactly-once: events that are still waiting are lost if the process is killed. See [Asynchronous persistence](docs/async-persistence.md) and [Reliability](docs/reliability.md).

## Documentation

- [Traces, spans, and failures](docs/tracing.md)
- [Metrics and cost](docs/metrics.md)
- [Finding runs](docs/querying.md)
- [Exporting traces](docs/export.md)
- [Asynchronous persistence](docs/async-persistence.md)
- [Reliability](docs/reliability.md): failures, retries, recovery, and shutdown
- [Performance](docs/performance.md) of persistence, with benchmarks
- [Architecture](docs/architecture.md), and that of [observability](docs/observability-architecture.md) and [asynchronous storage](docs/async-storage-architecture.md)
- [Tracing and storage](docs/tracing-storage-overview.md)
- [Product specification](docs/specification.md)
- [Contributing](CONTRIBUTING.md)

## License

See [LICENSE](LICENSE).
