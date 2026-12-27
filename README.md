# AgentGuard

AgentGuard is a Python testing and reliability framework for AI agents. It helps developers test agent behaviour, capture execution traces, monitor tool calls, detect loops, enforce execution limits, and identify regressions.

## Features

- Agent execution tracing
- Tool-call monitoring
- Test case definitions and behaviour assertions
- Execution limits and repeated tool-call detection
- CLI test execution
- Regression comparisons
- Optional LangGraph integration (implemented for the verified `0.6.11` API)
- A minimal dashboard for inspecting test runs

AgentGuard is designed as a modular Python SDK and CLI, with a future React and TypeScript dashboard. The core framework remains independent of LangGraph; LangGraph support is an optional integration. SQLite is the initial local persistence layer.

## Status

The tracing, storage, configuration, CLI inspection, and LangGraph integration foundations are implemented. Framework integrations beyond LangGraph, the testing/assertion engine, and the dashboard remain planned.

## Development

The project uses `uv` for Python dependency management. See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/specification.md](docs/specification.md) for setup and scope details.

