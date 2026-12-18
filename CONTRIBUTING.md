# Contributing to AgentGuard

Thanks for contributing. AgentGuard is currently in its foundation phase; keep changes small, focused, and aligned with [docs/specification.md](docs/specification.md).

## Development setup

Install the project and development dependencies with:

```bash
uv sync --extra dev
```

Run the checks with:

```bash
uv run pytest
uv run ruff check .
```

Please add or update tests for implemented behaviour. Keep the core independent of optional integrations, and do not add infrastructure dependencies outside the documented scope.

