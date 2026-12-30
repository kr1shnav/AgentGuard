# AgentGuard Product Specification

## Product

AgentGuard is a Python-based testing and reliability framework for AI agents. It provides an SDK and CLI for observing agent executions. Defining behavioural tests, enforcing safety limits, and comparing results over time are planned.

## Goals

- Make agent behaviour testable and repeatable.
- Capture execution traces and tool calls for inspection.
- Detect loops and enforce configurable execution limits.
- Identify behavioural regressions between test runs.
- Keep the framework modular and independent of any single agent runtime.

## MVP scope and status

AgentGuard is in early development. Observing and inspecting agent executions is implemented; testing and evaluating them is not.

| Capability | Status |
| --- | --- |
| Agent execution tracing | Implemented: ordered events, and [traces and spans](tracing.md) derived from them |
| Tool-call monitoring | Implemented, as far as [the framework reports tool calls](tracing.md#what-each-integration-records) |
| Optional framework integrations | Implemented for [LangGraph](integrations/langgraph.md), [LangChain](integrations/langchain.md), and the [OpenAI Agents SDK](integrations/openai-agents.md) |
| Local persistence | Implemented with SQLite, synchronous and [asynchronous](async-persistence.md) |
| Handling of storage failures | Implemented for asynchronous persistence: [bounded retries, and recovery](reliability.md) in the same process. Delivery is not exactly-once |
| Failure diagnostics | Implemented: [location, recovery, and category](tracing.md#failures) of failures |
| Metrics and cost estimation | Implemented: [timing, tokens, and cost](metrics.md), the last from prices that the user supplies |
| Querying and export | Implemented: [filters, sorting, and pages](querying.md), and [JSON and JSON Lines](export.md) |
| CLI for stored runs | Implemented: `list-runs`, `show-run`, `show-trace`, `inspect-run`, `metrics`, and `export` |
| Test case definitions | Planned |
| Behaviour assertions and evaluation | Planned |
| Execution limits | Planned |
| Repeated tool-call detection | Planned |
| CLI test execution | Planned |
| Regression comparisons | Planned |
| Minimal dashboard for inspecting test runs | Planned |

The package `agentguard.testing` and the directory `dashboard` are placeholders for planned work.

## Architecture

The project is a Python SDK with a Typer/Rich CLI. Pydantic defines the validated domain models and results. SQLite, accessed through SQLAlchemy, provides local persistence. FastAPI is a declared dependency for a local API that the dashboard may use; there is no API yet.

An adapter observes a framework and normalizes what it reports into events. The tracing service orders and stores them. Everything else is derived from the stored events when a run is read.

| Package | Responsibility |
| --- | --- |
| `agentguard.core` | Domain models and lifecycle rules |
| `agentguard.integrations` | Adapters, and the contract they share |
| `agentguard.tracing` | Dispatching, ordering, and recording events |
| `agentguard.storage` | The storage protocols, run queries, and the synchronous and asynchronous SQLite backends |
| `agentguard.observability` | Traces, failures, metrics, cost estimates, and export |
| `agentguard.cli` | Commands for stored runs |

These boundaries apply:

- The core must not depend on LangGraph, LangChain, the OpenAI Agents SDK, or any other agent framework or model provider. Framework support belongs in an optional integration module with its own optional dependency set.
- Adapters use public framework interfaces, do not patch frameworks, and do not change the results of an agent.
- `agentguard.observability` contains no knowledge of particular frameworks and stores nothing it derives.
- Other packages access persisted data through the storage protocols.
- Tracing, testing, storage, integrations, and CLI concerns remain modular.

The MVP will not introduce PostgreSQL, Redis, Celery, microservices, or unnecessary abstraction layers.

Details are in the documents on the [overall architecture](architecture.md), [adapters](integrations/adapter-architecture.md), [storage](storage-architecture.md), [asynchronous storage](async-storage-architecture.md), and [observability](observability-architecture.md).

## History

The first step established the package and documentation structure only. Tracing and SQLite storage followed, then the integrations for LangGraph, LangChain, and the OpenAI Agents SDK, and after them observability and asynchronous persistence.
