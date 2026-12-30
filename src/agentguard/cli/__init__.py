"""Command-line interface for AgentGuard."""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Annotated, Any, NoReturn
from uuid import UUID

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentguard.config import StorageConfig
from agentguard.core.enums import RunStatus
from agentguard.storage import (
    QueryableStorage,
    RunQuery,
    RunSort,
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
    error_console.print(f"[red]Error:[/red] {escape(message)}")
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


def _echo(text: str) -> None:
    """Print stored text without interpreting markup, styles, or control characters."""
    lines = (
        "".join(char if char.isprintable() else "\ufffd" for char in line)
        for line in text.split("\n")
    )
    encoding = sys.stdout.encoding or "utf-8"
    typer.echo("\n".join(lines).encode(encoding, "replace").decode(encoding))


def _timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        _error(f"invalid date: {value}", code=2)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _metadata(values: list[str]) -> dict[str, Any]:
    result = {}
    for item in values:
        key, separator, text = item.partition("=")
        if not separator:
            _error(f"metadata filter must be KEY=VALUE: {item}", code=2)
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            value = text
        result[key] = text if isinstance(value, (list, dict)) else value
    return result


@app.command("list-runs")
def list_runs(
    ctx: typer.Context,
    status: Annotated[list[RunStatus] | None, typer.Option(help="Status; repeatable.")] = None,
    framework: Annotated[
        list[str] | None, typer.Option(help="Framework, such as langgraph; repeatable.")
    ] = None,
    agent: Annotated[str | None, typer.Option(help="Exact agent name.")] = None,
    agent_contains: Annotated[str | None, typer.Option(help="Part of the agent name.")] = None,
    since: Annotated[
        str | None, typer.Option(help="Earliest start in ISO 8601; UTC without an offset.")
    ] = None,
    until: Annotated[
        str | None, typer.Option(help="Start before this time, in the same format.")
    ] = None,
    min_duration: Annotated[float | None, typer.Option(help="Seconds.")] = None,
    max_duration: Annotated[float | None, typer.Option(help="Seconds.")] = None,
    failures: Annotated[
        bool | None,
        typer.Option("--failures/--no-failures", help="Whether the run or a step in it failed."),
    ] = None,
    tool: Annotated[str | None, typer.Option(help="Name of a tool which was called.")] = None,
    model: Annotated[str | None, typer.Option(help="Name of a model which was called.")] = None,
    metadata: Annotated[
        list[str] | None,
        typer.Option(
            help="KEY=VALUE of run metadata; repeatable. "
            "true, null, and numbers are JSON values; quote them to match text."
        ),
    ] = None,
    sort: Annotated[RunSort | None, typer.Option(help="Default: started_at.")] = None,
    ascending: Annotated[bool, typer.Option("--ascending", help="Lowest first.")] = False,
    limit: Annotated[int | None, typer.Option(help="Runs per page, at most 1000.")] = None,
    offset: Annotated[int | None, typer.Option(help="Runs to skip.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print one JSON document.")] = False,
) -> None:
    """List persisted agent runs.

    Without options, all runs are listed in the order of their IDs. With any option, one
    page of matching runs is listed, newest first, 50 by default.
    """
    given = {
        "statuses": status,
        "frameworks": framework,
        "agent_name": agent,
        "agent_name_contains": agent_contains,
        "started_from": _timestamp(since),
        "started_before": _timestamp(until),
        "min_duration": min_duration,
        "max_duration": max_duration,
        "has_failures": failures,
        "tool_name": tool,
        "model_name": model,
        "metadata": _metadata(metadata or []) or None,
        "sort_by": sort,
        "descending": False if ascending else None,
        "limit": limit,
        "offset": offset,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if given or as_json:
        _list_matching_runs(ctx, given, as_json)
        return
    with _storage(_database_url(ctx)) as storage:
        try:
            run_ids = storage.list_run_ids()
            if not run_ids:
                console.print("No persisted runs found.")
                return
            console.print("Persisted runs:")
            for run_id in run_ids:
                run = storage.get_run(run_id)
                console.print(
                    f"Run ID {run.id} | Agent {run.agent_name} | Status {run.status} | "
                    f"Started {run.started_at.isoformat() if run.started_at else '-'}"
                )
        except StorageError as exc:
            _error(str(exc))


def _list_matching_runs(ctx: typer.Context, given: dict[str, Any], as_json: bool) -> None:
    try:
        query = RunQuery(**given)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(map(str, error["loc"]))
        _error(f"invalid filter: {where + ': ' if where else ''}{error['msg']}", code=2)
    with _storage(_database_url(ctx)) as storage:
        if not isinstance(storage, QueryableStorage):
            _error("the storage does not support queries")
        try:
            page = storage.query_runs(query)
        except StorageError as exc:
            _error(str(exc))
    if as_json:
        typer.echo(json.dumps(page.model_dump(mode="json"), indent=2))
        return
    if not page.runs:
        _echo("No matching runs on this page." if page.total else "No matching runs found.")
    for run in page.runs:
        _echo(
            f"Run ID {run.id} | Agent {run.agent_name} | Status {run.status} | "
            f"Started {run.started_at.isoformat() if run.started_at else '-'}"
        )
    if page.runs:
        _echo(f"Runs {page.offset + 1}-{page.offset + len(page.runs)} of {page.total}")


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
