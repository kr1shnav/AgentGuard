"""Command that runs the demo of ``examples/demo``."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

import typer

import agentguard
from agentguard.cli._common import database_url, echo, fail, open_storage, write_file
from agentguard.observability import PricingTable, write_trace
from agentguard.storage import StorageError
from agentguard.testing import Execution, load_execution

# The same names as in run_demo.py, so that both accept each other's directory.
MARKER, DATABASE, EXPORT = ".agentguard-demo", "demo.sqlite", "trace.json"
EXPORTED = 1  # The recovered run has the most to see.


def demo(
    ctx: typer.Context,
    output: Annotated[
        Path,
        typer.Option(
            metavar="DIRECTORY", help="New or empty directory, or that of an earlier demo."
        ),
    ] = Path("agentguard-demo"),
) -> None:
    """Record a small agent, and show what AgentGuard finds out about it.

    It needs no network and no API key: the model is scripted, while the tools,
    errors, and traces are real. One of the runs fails on purpose.

    The demo has a database of its own in the output directory. Another run of the
    demo adds to it.
    """
    if database_url(ctx) is not None:
        fail("the demo uses its own database, not --database-url; see --output", code=2)
    source = demo_directory()
    if source is None:
        fail("the files of the demo are missing; install AgentGuard again")
    output = output.expanduser().absolute()
    with _write_errors(output):
        _prepare(output)
        with _modules(source) as script:
            problems = _run(script, source, output)
    for problem in problems:
        typer.echo(f"Unexpected: {problem}", err=True)
    if problems:
        raise typer.Exit(1)


def demo_directory() -> Path | None:
    """Return the files of the demo: part of a wheel, or ``examples/demo`` of a clone."""
    package = Path(agentguard.__file__).resolve().parent
    for directory in (package / "_demo", package.parents[1] / "examples" / "demo"):
        if (directory / "run_demo.py").is_file():
            return directory
    return None


@contextmanager
def _modules(source: Path) -> Iterator[Any]:
    """Import ``run_demo`` and the modules that it needs from their directory."""
    sys.path.insert(0, str(source))
    try:
        yield importlib.import_module("run_demo")
    finally:
        sys.path.remove(str(source))


@contextmanager
def _write_errors(output: Path) -> Iterator[None]:
    try:
        yield
    except StorageError as exc:
        fail(f"{exc}: {output / DATABASE}")
    except OSError as exc:
        fail(f"cannot write {exc.filename or output}: {exc.strerror}")


def _prepare(output: Path) -> None:
    """Create the directory. Refuse one that has files, unless a demo made it."""
    if output.is_symlink() and not output.exists():
        fail(f"{output} is a link to nothing", code=2)
    if output.exists() and not output.is_dir():
        fail(f"{output} is not a directory", code=2)
    marker = output / MARKER
    if output.exists() and any(output.iterdir()) and not marker.is_file():
        fail(f"{output} has other files; choose another directory with --output", code=2)
    for path in (marker, output / DATABASE, output / EXPORT):
        # Writing would change a file somewhere else.
        if path.is_symlink() or (path.exists() and not path.is_file()):
            fail(f"{path} was not made by the demo; choose another directory", code=2)
    output.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        marker.write_text("This directory belongs to the AgentGuard demo.\n", encoding="utf-8")


def _run(script: Any, source: Path, output: Path) -> list[str]:
    """Execute and show everything. Return what did not go as intended."""
    pricing = PricingTable.from_file(source / "pricing.json")
    echo("A research assistant answers three questions. Its model is scripted; the tools,")
    echo("errors, and times are real. Tokens are counted words, prices are invented.")
    problems: list[str] = []
    runs: list[Execution] = []
    with open_storage(str(output / DATABASE)) as storage:
        for number, scenario in enumerate(script.SCENARIOS, start=1):
            run = load_execution(storage, script.record(storage, scenario), pricing)
            runs.append(run)
            problems += script.check(scenario, run)
            echo("")
            echo(f"{number}. {scenario.title}")
            script.show(scenario, run)
            echo(f"   Run ID:   {run.run.id}")
        exported = runs[EXPORTED].run.id
        write_file(
            output / EXPORT,
            lambda stream: write_trace(storage, exported, stream, pricing=pricing),
        )
    echo("")
    echo(f"Database:       {output / DATABASE}")
    echo(f"Exported run 2: {output / EXPORT}")
    _show_commands(script.quote(output / DATABASE), [item.run.id for item in runs])
    return problems


def _show_commands(database: str, runs: list[UUID]) -> None:
    # A program that "uv run" started is not on the PATH of the shell.
    prefix = "uv run " if "UV_RUN_RECURSION_DEPTH" in os.environ else ""
    command = f"  {prefix}agentguard --database-url {database}"
    _, recovered, failed = (str(run_id)[:8] for run_id in runs)
    echo("")
    echo("Look at what was recorded:")
    echo(f"{command} list-runs --table")
    echo(f"{command} inspect-run {recovered}")
    echo(f"{command} inspect-run {failed} --failures")
    echo(f"{command} metrics {recovered}")


__all__ = ["demo", "demo_directory"]
