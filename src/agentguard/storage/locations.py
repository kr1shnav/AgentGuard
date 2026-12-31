"""Database URLs for files with any name."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from sqlalchemy import URL, make_url
from sqlalchemy.exc import ArgumentError


def database_url(database: str) -> str | URL:
    """Return the URL of a path. A URL is returned as it is."""
    if database.startswith("sqlite://"):
        return database
    # Formatting the path into a URL would change "%41", "?", and "#".
    return URL.create("sqlite", database=str(Path(database).absolute()))


def database_file(database: str) -> Path:
    """Return the file of a path or URL.

    Raises:
        ValueError: If it does not name a file, such as an in-memory database.
    """
    return Path(_file_url(database).database or "").absolute()


def read_only_url(database: str) -> str:
    """Return a URL with which a backend opens an existing file without write access.

    SQLite then refuses every write and does not create a missing file. Creating
    missing tables is a write too, so the database must have been used before.

    Raises:
        ValueError: If the database is not a file.
    """
    url = _file_url(database)
    path = database_file(database).as_posix()
    # A network path starts with two slashes, which would introduce a host here.
    prefix = "file://" if path.startswith("//") else "file:"
    # SQLite decodes the name in a file URI, and SQLAlchemy that in its own URL.
    return url.set(
        database=prefix + quote(path, safe="/:"),
        query={**url.query, "mode": "ro", "uri": "true"},
    ).render_as_string(hide_password=False)


def _file_url(database: str) -> URL:
    try:
        url = make_url("sqlite://" if database == ":memory:" else database_url(database))
    except ArgumentError as exc:
        raise ValueError("invalid database URL") from exc
    if not url.database or url.database == ":memory:" or url.database.startswith("file:"):
        raise ValueError("the database must be a file")
    return url


__all__ = ["database_file", "database_url", "read_only_url"]
