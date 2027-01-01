# Contributing to AgentGuard

Thanks for contributing. AgentGuard is in early development: tracing, storage, framework integrations, observability, testing, and evaluation are implemented, while the dashboard is postponed. Keep changes small, focused, and aligned with the [specification](docs/specification.md), which lists the status of each capability.

## Development setup

AgentGuard requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Install the project with the development dependencies and all integrations:

```bash
uv sync --extra dev --extra langchain --extra langgraph --extra openai-agents --extra gemini
```

Tests of an integration are skipped if its framework is not installed, so install all of them before you validate a change.

## Validation

Run these checks before you commit; all must pass:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
git diff --check
```

`uv run ruff format .` applies the formatting. While you work, run only the affected tests, for example `uv run pytest tests/unit/test_run_queries.py`. For test coverage, use `uv run pytest --cov=agentguard`.

| Directory | Tests |
| --- | --- |
| `tests/unit` | Single modules |
| `tests/integration` | Adapters with their real frameworks, storage, concurrency, and the examples in the guides |
| `tests/e2e` | Complete workflows from an execution to the CLI |
| `examples/mini_research_agent/tests` | The Gemini example, without calls to Gemini |

- Add or update tests for implemented behaviour, and a regression test for a fixed defect.
- Tests must not need API keys or call paid services. Use fake or scripted models.
- Examples in the quickstart and in the integration, observability, testing, evaluation, asynchronous persistence, and reliability guides are executed by tests. The tables of options are compared with the code. Update both together.
- If you add or change a command or an option, update the [CLI reference](docs/cli.md). A test checks that it names all of them.
- If you change run queries or indexes, compare the results of `uv run python scripts/benchmark_observability.py`.

## Architecture boundaries

- Keep the core independent of optional integrations. Framework imports belong in the package of the adapter only, and its dependency in an optional extra.
- Adapters use public framework interfaces and must not change the results of an agent. New ones follow the [adapter architecture](docs/integrations/adapter-architecture.md).
- Events are the stored record. Derive spans, metrics, and failures from them in `agentguard.observability` instead of storing them; see the [observability architecture](docs/observability-architecture.md).
- Keep `StorageBackend` and `AsyncStorageBackend` stable, because other backends may implement them. Optional capabilities have their own protocol, such as `QueryableStorage` and `WriteBehindStorage`.
- Keep tracing, testing, and evaluation separate: tracing does not know tests, tests do not import evaluation, and neither writes to runs or events. See the [evaluation architecture](docs/evaluation-architecture.md).
- Change the `version` of an evaluator if the same execution would get another score.
- Do not block the event loop in asynchronous methods. Adapters wait for the storage through `agentguard.integrations.persistence` only; see the [adapter architecture](docs/integrations/adapter-architecture.md#synchronous-and-asynchronous-services).
- Report unknown values as unknown, not as zero, and do not add model prices to the code. A check without the needed facts is `unavailable`, not passed.
- With content capture disabled, inputs, outputs, and error messages must not reach the database.
- Do not add infrastructure dependencies outside the documented scope.

## Commits

Make one logical change per commit, together with its tests and documentation. Use [Conventional Commits](https://www.conventionalcommits.org/), such as `fix(storage): report failures to open a database as storage errors`.
