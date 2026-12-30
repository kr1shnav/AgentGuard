# AgentGuard

AgentGuard is an integration-first framework for tracing, testing, and evaluating AI agent execution. It helps developers understand agent behaviour, inspect execution traces, and improve the reliability of agentic applications.

## Status

AgentGuard is in early development. Available now:

- Execution tracing with ordered run, step, model, and tool events
- Local trace storage in SQLite
- A CLI for inspecting stored runs and traces
- Optional LangChain, LangGraph, and OpenAI Agents SDK integrations

Test definitions, behaviour assertions, evaluation, regression comparison, and the dashboard are planned and not implemented yet.

## Framework integrations

Integrations are optional and record agent executions through the same tracing and storage layer.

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
uv run agentguard show-run RUN_ID
uv run agentguard show-trace RUN_ID
```

The CLI reads `~/.agentguard/agentguard.sqlite` by default. Set `AGENTGUARD_DATABASE_URL`, or pass `--database-url PATH` before the command, to use another database.

## Documentation

- [Architecture](docs/architecture.md)
- [Tracing and storage](docs/tracing-storage-overview.md)
- [Product specification](docs/specification.md)
- [Contributing](CONTRIBUTING.md)

## License

See [LICENSE](LICENSE).
