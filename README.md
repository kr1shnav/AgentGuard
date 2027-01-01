# AgentGuard

AgentGuard is an integration-first framework for tracing, testing, and evaluating AI agent execution. It helps developers understand agent behaviour, inspect execution traces, and improve the reliability of agentic applications.

## Quick start

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/), but no API key. In a clone of this repository:

```shell
uv sync
uv run agentguard demo
```

The [demo](docs/demo.md) records a small agent that succeeds, recovers from an error, and fails. Then it evaluates a second version of the agent and finds what became worse. The model is scripted; the tools, errors, and traces are real. The results are in `agentguard-demo`, and the demo ends with commands to look at them.

The [quickstart](docs/quickstart.md) takes about five minutes: run the demo, inspect the failure, test the agent, and find the regression yourself. It also has notes for pip and PowerShell. If something does not work, run `uv run agentguard doctor` and see [troubleshooting](docs/troubleshooting.md).

## Status

AgentGuard is in early development. Available now:

- Execution tracing with ordered run, step, model, and tool events
- Local trace storage in SQLite, synchronous or [asynchronous](docs/async-persistence.md)
- [Traces](docs/tracing.md) derived from the events: a tree of agents, model calls, tools, and other steps, with durations and located failures
- [Metrics](docs/metrics.md): timing, token usage, and cost estimates from prices that you supply
- [Queries](docs/querying.md) for stored runs, and [export](docs/export.md) as JSON and JSON Lines
- [Tests](docs/testing.md) of agent behaviour: reusable cases in Python or JSON, and assertions about output, tools, order, duration, tokens, and cost
- [Evaluators](docs/evaluators.md) that score an execution, and model judges with a model that you supply
- [Datasets](docs/datasets.md) with aggregated results, and [comparison](docs/regression-testing.md) with a stored baseline
- A [CLI](docs/cli.md) for all of these, with JSON output and exit codes for scripts, and `doctor` to check an installation
- A [demo](docs/demo.md) in one command, without credentials or a network
- Optional LangChain, LangGraph, and OpenAI Agents SDK integrations

Limits that stop a running agent are planned and not implemented yet. The dashboard is postponed; the extra `dashboard` only reserves packages for it.

## Framework integrations

Integrations are optional and record agent executions through the same tracing and storage layer. How much detail a trace has [depends on the framework](docs/tracing.md#what-each-integration-records).

| Framework | Extra | Supported versions | Guide |
| --- | --- | --- | --- |
| LangChain | `agentguard[langchain]` | `langchain-core>=1.7.5,<2.0` | [LangChain](docs/integrations/langchain.md) |
| LangGraph | `agentguard[langgraph]` | `0.6.11` | [LangGraph](docs/integrations/langgraph.md) |
| OpenAI Agents SDK | `agentguard[openai-agents]` | `openai-agents>=0.28,<0.31` | [OpenAI Agents SDK](docs/integrations/openai-agents.md) |

To install them in a clone of this repository, name all that you need:

```shell
uv sync --extra langchain --extra langgraph --extra openai-agents
```

## Inspecting traces

```shell
uv run agentguard list-runs --table
uv run agentguard list-runs --failures --since 2026-01-01
uv run agentguard run-stats --by framework
uv run agentguard inspect-run latest --failures
uv run agentguard metrics RUN_ID
uv run agentguard show-trace RUN_ID
uv run agentguard export RUN_ID --output trace.json
```

`RUN_ID` is an ID, its first characters, or `latest`. `inspect-run` shows the spans and failures of a run, and `show-trace` its stored events. An export contains prompts, answers, and tool data unless you add `--no-content`.

The CLI reads `~/.agentguard/agentguard.sqlite` by default. Set `AGENTGUARD_DATABASE_URL`, or pass `--database-url PATH` before the command, to use another database, such as `agentguard-demo/demo.sqlite` of the demo. The [CLI reference](docs/cli.md) has all commands, options, and exit codes.

## Testing and evaluating agents

A test case is an input with expectations about the recorded execution:

```json
{
  "name": "support",
  "cases": [
    {
      "id": "refund",
      "input": "Refund order 7",
      "expected_tools": ["lookup_order", "refund"],
      "assertions": [{"type": "max_tokens", "limit": 1000}]
    }
  ]
}
```

A target is a function `(case, run_id)` that runs your agent with any of the integrations:

```shell
agentguard test suite.json --target my_agent:run
agentguard evaluate suite.json --target my_agent:run --evaluators evaluators.json
agentguard set-baseline main latest
```

After a change, evaluate again and run `agentguard compare main latest`. It exits with 1 if there is a regression.

A fact that was not recorded makes a check `unavailable`, never passed. AgentGuard calls no model for tests. Model judges are optional, need your explicit permission, and their scores are marked as generated by a model. See [Testing agents](docs/testing.md) and [Evaluators](docs/evaluators.md#model-judges).

## Asynchronous applications

`AsyncTracingService` and `create_async_storage_backend` store traces without blocking the event loop. They need no additional packages, use the same database file, and work with all three integrations. Writes are repeated for a limited time while the database is locked.

Delivery is not exactly-once: events that are still waiting are lost if the process is killed. See [Asynchronous persistence](docs/async-persistence.md) and [Reliability](docs/reliability.md).

## Documentation

- [Quickstart](docs/quickstart.md)
- [Demo](docs/demo.md), and its [source](examples/demo/README.md)
- [Research agent](examples/mini_research_agent/README.md) with Gemini and LangChain, a complete example with a real model
- [CLI reference](docs/cli.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Traces, spans, and failures](docs/tracing.md)
- [Metrics and cost](docs/metrics.md)
- [Finding runs](docs/querying.md)
- [Exporting traces](docs/export.md)
- [Testing agents](docs/testing.md)
- [Evaluators and model judges](docs/evaluators.md)
- [Datasets](docs/datasets.md)
- [Regression testing](docs/regression-testing.md)
- [Asynchronous persistence](docs/async-persistence.md)
- [Reliability](docs/reliability.md): failures, retries, recovery, and shutdown
- [Performance](docs/performance.md) of persistence, with benchmarks
- [Architecture](docs/architecture.md), and that of [observability](docs/observability-architecture.md), [evaluation](docs/evaluation-architecture.md), and [asynchronous storage](docs/async-storage-architecture.md)
- [Tracing and storage](docs/tracing-storage-overview.md)
- [Product specification](docs/specification.md)
- [Contributing](CONTRIBUTING.md)

## License

See [LICENSE](LICENSE).
