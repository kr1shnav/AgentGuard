"""Helpers shared by the commands."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, NoReturn, TextIO
from uuid import UUID

import typer
from rich.console import Console
from rich.markup import escape

from agentguard.config import StorageConfig
from agentguard.diagnostics import database_path
from agentguard.observability import PricingTable
from agentguard.storage import (
    StorageBackend,
    StorageError,
    create_storage_backend,
    database_file,
)
from agentguard.storage.locations import TABLES, stored_tables

error_console = Console(stderr=True)

PricingOption = Annotated[
    Path | None, typer.Option(help="JSON file with your model prices, for cost estimates.")
]
AllOption = Annotated[bool, typer.Option("--all", help="Print everything, also in a terminal.")]
OutputOption = Annotated[
    Path | None, typer.Option("--output", "-o", help="Also write the JSON document to this file.")
]
ForceOption = Annotated[bool, typer.Option("--force", help="Replace an existing file.")]
JsonOption = Annotated[bool, typer.Option("--json", help="Print one JSON document.")]


def fail(message: str, *, code: int = 1) -> NoReturn:
    # Wrapping would break paths and IDs, which are often copied.
    error_console.print(f"[red]Error:[/red] {escape(message)}", soft_wrap=True)
    raise typer.Exit(code=code)


def examples(*arguments: str) -> str:
    """Return the text about examples at the end of a help page."""
    # Blank lines keep each command on a line of its own.
    return "\n\n".join(("Examples:", *(f"agentguard {line}" for line in arguments)))


def note(message: str) -> None:
    """Tell the user something without changing the output of the command."""
    error_console.print(f"[yellow]Note:[/yellow] {escape(message)}", soft_wrap=True)


@contextmanager
def open_storage(
    database_url: str | None,
    create: Callable[[StorageConfig | None], Any] = create_storage_backend,
    error_code: int = 1,
    *,
    reading: bool = False,
) -> Iterator[Any]:
    """Open the storage which ``create`` returns for the configured database.

    A missing database is only created for writing. Otherwise it would hide that
    the path is wrong.
    """
    try:
        config = StorageConfig(database_url) if database_url is not None else StorageConfig()
    except ValueError as exc:
        fail(str(exc), code=error_code)
    if reading and not _has_content(config, error_code):
        config = StorageConfig.in_memory()
    try:
        backend: StorageBackend = create(config)
    except StorageError as exc:
        fail(f"{exc}: {_describe(config)}", code=error_code)
    except OSError as exc:
        fail(f"cannot open {_describe(config)}: {exc.strerror}", code=error_code)
    try:
        yield backend
    finally:
        backend.close()


def shown_items(limit: int | None, everything: bool, default: int) -> int | None:
    """Return how many items to print; ``None`` is all of them.

    Only a person at a terminal gets the default. A file or a program gets
    everything, unless it asks for less.
    """
    if limit is not None and everything:
        fail("--all cannot be combined with a limit", code=2)
    if limit is not None or everything:
        return limit
    return default if is_terminal() else None


def is_terminal() -> bool:
    return sys.stdout.isatty()


def _has_content(config: StorageConfig, error_code: int) -> bool:
    """Return whether there is something to read.

    Opening a file with a backend would add tables to it, also to an empty one and
    to that of another program.
    """
    try:
        file = database_file(str(config.database_url))
    except ValueError:
        return True
    if not file.exists():
        note(f"the database {file} does not exist yet")
        return False
    try:
        tables = stored_tables(file)
    except sqlite3.Error:
        return True  # Opening it explains what is wrong.
    if tables and not tables & TABLES:
        fail(f"{file} is a database of another program", code=error_code)
    return bool(tables)


def _describe(config: StorageConfig) -> str:
    """Return the database without the options of its URL, which can be secret."""
    try:
        return str(database_file(str(config.database_url)))
    except ValueError:
        return "in memory"


def parse_run_id(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError:
        fail(f"invalid run ID: {value}", code=2)


def database_url(ctx: typer.Context) -> str | None:
    return ctx.ensure_object(dict).get("database_url")


def printable(text: str) -> str:
    """Return stored text on one line, as far as the output can show it."""
    text = "".join(char if char.isprintable() else "\ufffd" for char in text)
    encoding = sys.stdout.encoding or "utf-8"
    return text.encode(encoding, "replace").decode(encoding)


def echo(line: str) -> None:
    """Print one line without interpreting markup, styles, or control characters."""
    echo_lines((line,))


def echo_lines(lines: Iterable[str]) -> None:
    """Print lines. A line break inside one is replaced, as stored text could forge a line."""
    with closed_output():
        typer.echo("\n".join(map(printable, lines)))


def echo_json(document: Any) -> None:
    with closed_output():
        typer.echo(json.dumps(document, indent=2))


@contextmanager
def closed_output() -> Iterator[None]:
    """Report output that a program such as ``head`` closed in the same way everywhere.

    Click ends the command silently with the exit code 1 for a broken pipe only,
    but Windows reports an invalid argument.
    """
    try:
        yield
    except OSError as exc:
        if exc.errno not in (errno.EPIPE, errno.EINVAL):
            raise
        # The rest of the buffer is written at exit, which would fail once more.
        with open(os.devnull, "wb") as nowhere:
            os.dup2(nowhere.fileno(), sys.stdout.fileno())
        raise BrokenPipeError(errno.EPIPE, "the output was closed") from exc


def check_output(ctx: typer.Context, path: Path | None, force: bool) -> None:
    """Refuse to replace a file without ``--force``, and the database in any case."""
    if path is None:
        return
    if path.is_dir():
        fail(f"{path} is a directory; name a file", code=2)
    if not path.is_file():
        return
    database = database_path(database_url(ctx))
    if database is not None and database.exists() and path.samefile(database):
        fail(f"{path} is the database; choose another file", code=2)
    if not force:
        fail(f"file exists: {path}; use --force to replace it", code=2)


def write_document(path: Path, document: Any) -> None:
    """Write a JSON document as UTF-8, which a redirection in PowerShell does not."""
    text = json.dumps(document, indent=2) + "\n"
    try:
        write_file(path, lambda stream: stream.write(text))
    except OSError as exc:
        fail(f"cannot write {path}: {exc.strerror}", code=2)
    typer.echo(f"Wrote {path}.", err=True)


def write_file(path: Path, write: Callable[[TextIO], Any]) -> None:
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


def parse_metadata(
    values: list[str], label: str = "metadata", *, exact: bool = False
) -> dict[str, Any]:
    """Read ``KEY=VALUE`` items. Lists and objects stay text.

    With ``exact`` so does everything that JSON would write differently, such as
    the version 1.10 or the commit 12e4567.
    """
    result = {}
    for item in values:
        key, separator, text = item.partition("=")
        if not separator:
            fail(f"{label} must be KEY=VALUE: {item}", code=2)
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            value = text
        is_text = isinstance(value, (list, dict)) or (exact and _written(value) != text)
        result[key] = text if is_text else value
    return result


def _written(value: Any) -> str | None:
    try:
        return json.dumps(value, allow_nan=False)
    except ValueError:
        return None


def load_pricing(path: Path | None) -> PricingTable | None:
    if path is None:
        return None
    try:
        return PricingTable.from_file(path)
    except OSError as exc:
        fail(f"cannot read pricing file {path}: {exc.strerror}", code=2)
    except ValueError as exc:
        fail(str(exc), code=2)
