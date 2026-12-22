"""Command-line interface for AgentGuard."""

from contextlib import contextmanager
from typing import Iterator, NoReturn
from uuid import UUID

import typer
from rich.console import Console
from rich.table import Table

from agentguard.config import StorageConfig
from agentguard.storage import (
    StorageBackend,
    StorageError,
    StorageNotFoundError,
    create_storage_backend,
)

app = typer.Typer(help="AgentGuard command-line interface.")
console = Console()
error_console = Console(stderr=True)


@app.callback()
def _main(
    ctx: typer.Context,
    database_url: str | None = typer.Option(
        None,
        "--database-url",
        help="SQLite database path or URL; overrides AGENTGUARD_DATABASE_URL.",
    ),
) -> None:
    """Provide the AgentGuard command-line interface."""
    ctx.ensure_object(dict)
    ctx.obj["database_url"] = database_url


def _error(message: str, *, code: int = 1) -> NoReturn:
    error_console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(code=code)


@contextmanager
def _storage(database_url: str | None) -> Iterator[StorageBackend]:
    try:
        config = StorageConfig(database_url) if database_url is not None else None
        backend = create_storage_backend(config)
    except (StorageError, ValueError) as exc:
        _error(str(exc))
    try:
        yield backend
    finally:
        backend.close()


def _parse_run_id(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError as exc:
        _error(f"invalid run ID: {value}", code=2)
        raise AssertionError from exc


def _database_url(ctx: typer.Context) -> str | None:
    return ctx.ensure_object(dict).get("database_url")


@app.command("list-runs")
def list_runs(ctx: typer.Context) -> None:
    """List persisted agent runs."""
    with _storage(_database_url(ctx)) as storage:
        try:
            run_ids = storage.list_run_ids()
            if not run_ids:
                console.print("No persisted runs found.")
                return
            table = Table("Run ID", "Agent", "Status", "Started", title="Persisted runs")
            for run_id in run_ids:
                run = storage.get_run(run_id)
                table.add_row(
                    str(run.id),
                    run.agent_name,
                    str(run.status),
                    run.started_at.isoformat() if run.started_at else "-",
                )
            console.print(table)
        except StorageError as exc:
            _error(str(exc))


@app.command("show-run")
def show_run(ctx: typer.Context, run_id: str = typer.Argument(..., help="Agent run UUID.")) -> None:
    """Show persisted details for one agent run."""
    parsed_id = _parse_run_id(run_id)
    with _storage(_database_url(ctx)) as storage:
        try:
            run = storage.get_run(parsed_id)
        except StorageNotFoundError:
            _error(f"run not found: {parsed_id}", code=2)
        except StorageError as exc:
            _error(str(exc))
        table = Table("Field", "Value", title="Agent run")
        table.add_row("ID", str(run.id))
        table.add_row("Agent", run.agent_name)
        table.add_row("Status", str(run.status))
        table.add_row("Started", run.started_at.isoformat() if run.started_at else "-")
        table.add_row("Finished", run.finished_at.isoformat() if run.finished_at else "-")
        table.add_row("Metadata", repr(run.metadata))
        console.print(table)


@app.command("show-trace")
def show_trace(
    ctx: typer.Context, run_id: str = typer.Argument(..., help="Agent run UUID.")
) -> None:
    """Show persisted trace events for one agent run."""
    parsed_id = _parse_run_id(run_id)
    with _storage(_database_url(ctx)) as storage:
        try:
            trace = storage.get_trace(parsed_id)
        except StorageNotFoundError:
            _error(f"run not found: {parsed_id}", code=2)
        except StorageError as exc:
            _error(str(exc))
        if not trace.events:
            console.print(f"No events recorded for run {parsed_id}.")
            return
        console.print("Trace events:")
        for event in trace.events:
            console.print(
                f"Sequence {event.sequence} | Type {event.event_type} | "
                f"Timestamp {event.timestamp.isoformat()} | Event ID {event.id} | "
                f"Step ID {event.step_id or '-'}"
            )


def main() -> None:
    """Run the AgentGuard CLI."""
    app()
