# AgentGuard

AgentGuard is a Python testing and reliability framework for AI agents. It helps developers test agent behaviour, capture execution traces, monitor tool calls, detect loops, enforce execution limits, and identify regressions.

## Planned features

- Agent execution tracing
- Tool-call monitoring
- Test case definitions and behaviour assertions
- Execution limits and repeated tool-call detection
- CLI test execution
- Regression comparisons
- Optional LangGraph integration
- A minimal dashboard for inspecting test runs

AgentGuard is designed as a modular Python SDK and CLI, with a future React and TypeScript dashboard. The core framework remains independent of LangGraph; LangGraph support is an optional integration. SQLite is the planned local persistence layer.

## Status

This repository contains the project foundation only. The tracing and testing engines are not implemented yet.

## Development

The project uses `uv` for Python dependency management. See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/specification.md](docs/specification.md) for setup and scope details.

