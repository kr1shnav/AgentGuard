"""Command-line interface for AgentGuard."""

import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table
from rich.text import Text

from agentguard.cli._common import (
    JsonOption,
    PricingOption,
    closed_output,
    database_url,
    echo,
    echo_json,
    fail,
    load_pricing,
    open_storage,
    parse_metadata,
    printable,
)
from agentguard.cli._evaluation import COMMANDS
from agentguard.cli._find import RUN_HELP, find_evaluations_of_run, find_run_id
from agentguard.cli._render import render_metrics, render_trace
from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun
from agentguard.observability import (
    ExportFormat,
    RunTrace,
    compute_metrics,
    diagnose,
    load_trace,
    write_trace,
)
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


def _storage(database_url: str | None) -> AbstractContextManager[StorageBackend]:
    return open_storage(database_url, create_storage_backend, reading=True)


_RunId = Annotated[str, typer.Argument(help=RUN_HELP)]


@contextmanager
def _run_errors() -> Iterator[None]:
    try:
        yield
    except StorageNotFoundError as exc:  # Deleted in the meantime.
        fail(str(exc), code=2)
    except StorageError as exc:
        fail(str(exc))


def _timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        fail(f"invalid date: {value}", code=2)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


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
    limit: Annotated[
        int | None, typer.Option(help="Runs per page, at most 1000; default: 50.")
    ] = None,
    offset: Annotated[int | None, typer.Option(help="Runs to skip.")] = None,
    as_json: JsonOption = False,
) -> None:
    """List persisted agent runs.

    Without options, all runs are listed in the order of their IDs.

    With any option, one page of matching runs is listed, newest first.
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
        "metadata": parse_metadata(metadata or [], "metadata filter") or None,
        "sort_by": sort,
        "descending": False if ascending else None,
        "limit": limit,
        "offset": offset,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if given or as_json:
        _list_matching_runs(ctx, given, as_json)
        return
    with _storage(database_url(ctx)) as storage:
        try:
            run_ids = storage.list_run_ids()
            if not run_ids:
                echo("No persisted runs found.")
                return
            echo("Persisted runs:")
            for run_id in run_ids:
                echo(_run_line(storage.get_run(run_id)))
        except StorageError as exc:
            fail(str(exc))


def _list_matching_runs(ctx: typer.Context, given: dict[str, Any], as_json: bool) -> None:
    try:
        query = RunQuery(**given)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(map(str, error["loc"]))
        fail(f"invalid filter: {where + ': ' if where else ''}{error['msg']}", code=2)
    with _storage(database_url(ctx)) as storage:
        if not isinstance(storage, QueryableStorage):
            fail("the storage does not support queries")
        try:
            page = storage.query_runs(query)
        except StorageError as exc:
            fail(str(exc))
    if as_json:
        echo_json(page.model_dump(mode="json"))
        return
    if not page.runs:
        echo("No matching runs on this page." if page.total else "No matching runs found.")
    for run in page.runs:
        echo(_run_line(run))
    if page.runs:
        echo(f"Runs {page.offset + 1}-{page.offset + len(page.runs)} of {page.total}")


def _run_line(run: AgentRun) -> str:
    return (
        f"Run ID {run.id} | Agent {printable(run.agent_name)} | Status {run.status} | "
        f"Started {run.started_at.isoformat() if run.started_at else '-'}"
    )


@app.command("show-run")
def show_run(ctx: typer.Context, run_id: _RunId, as_json: JsonOption = False) -> None:
    """Show persisted details for one agent run, and where it was evaluated."""
    with _storage(database_url(ctx)) as storage, _run_errors():
        run = storage.get_run(find_run_id(storage, run_id))
        evaluations = find_evaluations_of_run(database_url(ctx), run.id)
        if as_json:
            found = [item.model_dump(mode="json") for item in evaluations]
            echo_json({**run.model_dump(mode="json"), "evaluations": found})
            return
        table = Table("Field", "Value", title="Agent run")
        table.add_row("ID", str(run.id))
        table.add_row("Agent", Text(printable(run.agent_name)))
        table.add_row("Status", str(run.status))
        table.add_row("Started", run.started_at.isoformat() if run.started_at else "-")
        table.add_row("Finished", run.finished_at.isoformat() if run.finished_at else "-")
        table.add_row("Metadata", Text(printable(repr(run.metadata))))
        with closed_output():
            console.print(table)
        for item in evaluations:
            echo(
                f"Evaluated in {printable(item.evaluation_name)} ({item.evaluation_id}), "
                f"case {printable(item.case_id)}: {item.status}"
            )


@app.command("show-trace")
def show_trace(ctx: typer.Context, run_id: _RunId) -> None:
    """Show persisted trace events for one agent run."""
    with _storage(database_url(ctx)) as storage, _run_errors():
        parsed_id = find_run_id(storage, run_id)
        trace = storage.get_trace(parsed_id)
        if not trace.events:
            echo(f"No events recorded for run {parsed_id}.")
            return
        echo("Trace events:")
        for event in trace.events:
            echo(
                f"Sequence {event.sequence} | Type {printable(event.event_type)} | "
                f"Timestamp {event.timestamp.isoformat()} | Event ID {event.id} | "
                f"Step ID {event.step_id or '-'}"
            )


def _load(ctx: typer.Context, run_id: str) -> RunTrace:
    with _storage(database_url(ctx)) as storage, _run_errors():
        return load_trace(storage, find_run_id(storage, run_id))


@app.command("inspect-run")
def inspect_run(ctx: typer.Context, run_id: _RunId) -> None:
    """Show the spans of a run as a tree, with its failures.

    Use the export command for the same information as JSON.
    """
    trace = _load(ctx, run_id)
    echo("\n".join(render_trace(trace, compute_metrics(trace), diagnose(trace))))


@app.command("metrics")
def metrics(
    ctx: typer.Context,
    run_id: _RunId,
    pricing: PricingOption = None,
    as_json: JsonOption = False,
) -> None:
    """Show timing, token, and cost figures of a run."""
    table = load_pricing(pricing)
    result = compute_metrics(_load(ctx, run_id), table)
    if as_json:
        echo_json(result.model_dump(mode="json"))
    else:
        echo("\n".join(render_metrics(result)))


@app.command("export")
def export(
    ctx: typer.Context,
    run_id: _RunId,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="File to write; default: stdout.")
    ] = None,
    format: Annotated[
        ExportFormat, typer.Option(help="One JSON document or JSON Lines.")
    ] = ExportFormat.JSON,
    events: Annotated[
        bool, typer.Option("--events/--no-events", help="Include the recorded events.")
    ] = True,
    content: Annotated[
        bool,
        typer.Option(
            "--content/--no-content",
            help="Include inputs, outputs, error messages, and custom metadata.",
        ),
    ] = True,
    pricing: PricingOption = None,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing file.")] = False,
) -> None:
    """Export a run with its spans, metrics, failures, and events."""
    table = load_pricing(pricing)
    if output is not None and output.is_file() and not force:
        fail(f"file exists: {output}; use --force to replace it", code=2)

    def write(stream: Any) -> None:
        write_trace(
            storage,
            parsed_id,
            stream,
            format=format,
            include_events=events,
            include_content=content,
            pricing=table,
        )

    with _storage(database_url(ctx)) as storage, _run_errors():
        parsed_id = find_run_id(storage, run_id)
        if output is None:
            with closed_output():
                write(sys.stdout)
                sys.stdout.flush()
            return
        if output.is_dir():
            fail(f"{output} is a directory; name a file", code=2)
        try:
            _write_file(output, write)
        except OSError as exc:
            fail(f"cannot write {output}: {exc.strerror}")
    typer.echo(f"Exported run {parsed_id}.", err=True)


def _write_file(path: Path, write: Any) -> None:
    """Write a file completely or not at all."""
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with open(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            write(stream)
        os.replace(name, path)
    except BaseException:
        os.unlink(name)
        raise


for _name, _command in COMMANDS.items():
    app.command(_name)(_command)


def main() -> None:
    """Run the AgentGuard CLI."""
    app()
