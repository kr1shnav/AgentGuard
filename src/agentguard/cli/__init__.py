"""Command-line interface for AgentGuard."""

import os
import sys
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from itertools import islice
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from agentguard import __version__
from agentguard.cli import _filters
from agentguard.cli._common import (
    AllOption,
    JsonOption,
    PricingOption,
    closed_output,
    database_url,
    echo,
    echo_json,
    echo_lines,
    examples,
    fail,
    is_terminal,
    load_pricing,
    open_storage,
    printable,
    shown_items,
)
from agentguard.cli._doctor import doctor
from agentguard.cli._evaluation import COMMANDS, EXAMPLES
from agentguard.cli._find import RUN_HELP, SHORT_ID, find_evaluations_of_run, find_run_id
from agentguard.cli._render import format_seconds, render_metrics, render_trace
from agentguard.cli._stats import run_stats
from agentguard.core.models import AgentRun
from agentguard.observability import (
    ExportFormat,
    RunTrace,
    compute_metrics,
    diagnose,
    iter_run_events,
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

RUNS, TESTING, SETUP = "Runs", "Testing and evaluation", "Setup"

app = typer.Typer(
    help="Record, inspect, and test the runs of AI agents.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # They can hold prompts and answers.
    context_settings={"help_option_names": ["-h", "--help"]},
)
console = Console()


def _show_version(value: bool) -> None:
    if value:
        echo(f"agentguard {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    ctx: typer.Context,
    database_url: str | None = typer.Option(
        None,
        "--database-url",
        help="SQLite database path or URL; overrides AGENTGUARD_DATABASE_URL.",
    ),
    version: bool = typer.Option(
        False, "--version", callback=_show_version, is_eager=True, help="Show the version."
    ),
) -> None:
    """Record, inspect, and test the runs of AI agents.

    Options such as --database-url go before the command:

    agentguard --database-url runs.sqlite list-runs --table
    """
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


@app.command(
    "list-runs",
    rich_help_panel=RUNS,
    epilog=examples(
        "list-runs --table --status failed --limit 20",
        "list-runs --since 2026-01-31 --tool search --json",
    ),
)
def list_runs(
    ctx: typer.Context,
    status: _filters.Status = None,
    framework: _filters.Framework = None,
    agent: _filters.Agent = None,
    agent_contains: _filters.AgentContains = None,
    since: _filters.Since = None,
    until: _filters.Until = None,
    min_duration: _filters.MinDuration = None,
    max_duration: _filters.MaxDuration = None,
    failures: _filters.Failures = None,
    tool: _filters.Tool = None,
    model: _filters.Model = None,
    metadata: _filters.Metadata = None,
    sort: Annotated[RunSort | None, typer.Option(help="Default: started_at.")] = None,
    ascending: Annotated[bool, typer.Option("--ascending", help="Lowest first.")] = False,
    limit: Annotated[
        int | None, typer.Option(help="Runs per page, at most 1000; default: 50.")
    ] = None,
    offset: Annotated[int | None, typer.Option(help="Runs to skip.")] = None,
    as_table: Annotated[
        bool, typer.Option("--table", help="Print a table with short IDs and durations.")
    ] = False,
    as_json: JsonOption = False,
) -> None:
    """List persisted agent runs.

    Without options, all runs are listed in the order of their IDs.

    With any option, one page of matching runs is listed, newest first.
    """
    if as_table and as_json:
        fail("--table cannot be combined with --json", code=2)
    given = _filters.given_filters(
        status,
        framework,
        agent,
        agent_contains,
        since,
        until,
        min_duration,
        max_duration,
        failures,
        tool,
        model,
        metadata,
    )
    page = {
        "sort_by": sort,
        "descending": False if ascending else None,
        "limit": limit,
        "offset": offset,
    }
    given |= {name: value for name, value in page.items() if value is not None}
    if given or as_json or as_table:
        _list_matching_runs(ctx, _filters.build_query(given), as_json, as_table)
        return
    with _storage(database_url(ctx)) as storage, _run_errors():
        run_ids = storage.list_run_ids()
        if not run_ids:
            echo("No persisted runs found.")
            return
        echo("Persisted runs:")
        for run_id in run_ids:
            echo(_run_line(storage.get_run(run_id)))


def _list_matching_runs(ctx: typer.Context, query: RunQuery, as_json: bool, as_table: bool) -> None:
    with _storage(database_url(ctx)) as storage, _run_errors():
        if not isinstance(storage, QueryableStorage):
            fail("the storage does not support queries")
        page = storage.query_runs(query)
    if as_json:
        echo_json(page.model_dump(mode="json"))
        return
    if not page.runs:
        echo("No matching runs on this page." if page.total else "No matching runs found.")
        return
    if as_table:
        _print_table(page.runs)
    else:
        for run in page.runs:
            echo(_run_line(run))
    echo(f"Runs {page.offset + 1}-{page.offset + len(page.runs)} of {page.total}")


def _print_table(runs: Iterable[AgentRun]) -> None:
    table = Table()
    for name in ("Run", "Started", "Agent", "Framework", "Status", "Duration"):
        # Cut text would end with an ellipsis, which not every console can show.
        if name in ("Agent", "Framework"):
            table.add_column(name, overflow="fold")
        else:
            table.add_column(name, no_wrap=True, overflow="crop")
    for run in runs:
        trace = RunTrace(run=run)
        table.add_row(
            str(run.id)[:SHORT_ID],
            f"{run.started_at:%Y-%m-%d %H:%M:%S}" if run.started_at else "-",
            Text(printable(run.agent_name)),
            Text(printable(trace.framework or "-")),
            str(run.status),
            format_seconds(trace.run_duration.seconds) if trace.run_duration else "-",
        )
    with closed_output():
        _table_console().print(table)


def _table_console() -> Console:
    # A file has no width to respect.
    return console if is_terminal() else Console(width=200)


def _run_line(run: AgentRun) -> str:
    return (
        f"Run ID {run.id} | Agent {printable(run.agent_name)} | Status {run.status} | "
        f"Started {run.started_at.isoformat() if run.started_at else '-'}"
    )


@app.command(
    "show-run", rich_help_panel=RUNS, epilog=examples("show-run latest", "show-run 1b9d6bcd --json")
)
def show_run(ctx: typer.Context, run_id: _RunId, as_json: JsonOption = False) -> None:
    """Show persisted details for one agent run, and where it was evaluated."""
    with _storage(database_url(ctx)) as storage, _run_errors():
        run = storage.get_run(find_run_id(storage, run_id))
        evaluations = find_evaluations_of_run(database_url(ctx), run.id)
        if as_json:
            found = [item.model_dump(mode="json") for item in evaluations]
            echo_json({**run.model_dump(mode="json"), "evaluations": found})
            return
        table = Table(title="Agent run")
        table.add_column("Field", no_wrap=True, overflow="crop")
        table.add_column("Value", overflow="fold")
        table.add_row("ID", str(run.id))
        table.add_row("Agent", Text(printable(run.agent_name)))
        table.add_row("Status", str(run.status))
        table.add_row("Started", run.started_at.isoformat() if run.started_at else "-")
        table.add_row("Finished", run.finished_at.isoformat() if run.finished_at else "-")
        table.add_row("Metadata", Text(printable(repr(run.metadata))))
        with closed_output():
            _table_console().print(table)
        for item in evaluations:
            echo(
                f"Evaluated in {printable(item.evaluation_name)} ({item.evaluation_id}), "
                f"case {printable(item.case_id)}: {item.status}"
            )


@app.command(
    "show-trace",
    rich_help_panel=RUNS,
    epilog=examples(
        "show-trace latest --type tool_failed", "show-trace 1b9d6bcd --after 100 --limit 50"
    ),
)
def show_trace(
    ctx: typer.Context,
    run_id: _RunId,
    after: Annotated[
        int,
        typer.Option(
            metavar="SEQUENCE", max=2**63 - 1, help="Continue after this sequence number."
        ),
    ] = -1,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Number of events; default in a terminal: 100.")
    ] = None,
    event_type: Annotated[
        list[str] | None,
        typer.Option("--type", help="Type, such as tool_failed; repeatable."),
    ] = None,
    everything: AllOption = False,
    as_json: JsonOption = False,
) -> None:
    """Show persisted trace events for one agent run.

    With --json, the events have their payloads: prompts, answers, and tool data.
    """
    size = shown_items(limit, everything, 100)
    if as_json and limit is None:
        size = None
    with _storage(database_url(ctx)) as storage, _run_errors():
        parsed_id = find_run_id(storage, run_id)
        events = (
            event
            for event in iter_run_events(storage, parsed_id, after_sequence=after)
            if not event_type or event.event_type in event_type
        )
        page = tuple(islice(events, size))
        has_more = next(events, None) is not None
        if as_json:
            found = [event.model_dump(mode="json") for event in page]
            echo_json({"run_id": str(parsed_id), "events": found, "has_more": has_more})
            return
        if not page:
            if event_type or after >= 0:
                echo("No matching events.")
            else:
                echo(f"No events recorded for run {parsed_id}.")
            return
        echo("Trace events:")
        for event in page:
            echo(
                f"Sequence {event.sequence} | Type {printable(event.event_type)} | "
                f"Timestamp {event.timestamp.isoformat()} | Event ID {event.id} | "
                f"Step ID {event.step_id or '-'}"
            )
        if has_more:
            echo(f"More events follow; continue with --after {page[-1].sequence}, or use --all.")


def _load(ctx: typer.Context, run_id: str) -> RunTrace:
    with _storage(database_url(ctx)) as storage, _run_errors():
        return load_trace(storage, find_run_id(storage, run_id))


@app.command(
    "inspect-run",
    rich_help_panel=RUNS,
    epilog=examples("inspect-run latest", "inspect-run 1b9d6bcd --failures"),
)
def inspect_run(
    ctx: typer.Context,
    run_id: _RunId,
    max_spans: Annotated[
        int | None, typer.Option(min=1, help="Number of spans; default in a terminal: 200.")
    ] = None,
    depth: Annotated[
        int | None, typer.Option(min=1, help="Levels of the tree; 1 shows only the outermost.")
    ] = None,
    failures: Annotated[
        bool, typer.Option("--failures", help="Only failed spans and those around them.")
    ] = False,
    everything: AllOption = False,
    as_json: JsonOption = False,
) -> None:
    """Show the spans of a run as a tree, with its failures.

    With --json, it prints the same document as export --no-events.
    """
    if as_json:
        if max_spans is not None or depth is not None or failures:
            fail("--json always has all spans; it cannot be combined with a selection", code=2)
        with _storage(database_url(ctx)) as storage, _run_errors(), closed_output():
            write_trace(storage, find_run_id(storage, run_id), sys.stdout, include_events=False)
        return
    limit = shown_items(max_spans, everything, 200)
    trace = _load(ctx, run_id)
    lines = render_trace(
        trace,
        compute_metrics(trace),
        diagnose(trace),
        limit=limit,
        max_depth=depth,
        failures_only=failures,
    )
    echo_lines(lines)


@app.command(
    "metrics", rich_help_panel=RUNS, epilog=examples("metrics latest --pricing pricing.json")
)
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
        echo_lines(render_metrics(result))


@app.command(
    "export",
    rich_help_panel=RUNS,
    epilog=examples("export latest --output run.json", "export latest --format jsonl --no-content"),
)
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
    if path.exists() and not path.is_file():  # A device or a pipe cannot be replaced.
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            write(stream)
        return
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with open(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            write(stream)
        os.replace(name, path)
    except BaseException:
        os.unlink(name)
        raise


app.command(
    "run-stats",
    rich_help_panel=RUNS,
    epilog=examples("run-stats --by framework --since 2026-01-31"),
)(run_stats)
for _name, _command in COMMANDS.items():
    app.command(_name, rich_help_panel=TESTING, epilog=examples(*EXAMPLES[_name]))(_command)
app.command("doctor", rich_help_panel=SETUP, epilog=examples("doctor", "doctor --json"))(doctor)


def main() -> None:
    """Run the AgentGuard CLI."""
    app()
