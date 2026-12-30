"""Factories for configured AgentGuard storage backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentguard.config import StorageConfig
from agentguard.storage.async_sqlite import AsyncSQLiteStorageBackend
from agentguard.storage.protocol import StorageBackend
from agentguard.storage.sqlite import SQLiteStorageBackend


def create_storage_backend(config: StorageConfig | None = None) -> StorageBackend:
    """Create a configured SQLite backend with an independent lifecycle."""
    return SQLiteStorageBackend(_prepared_database(config))


def create_async_storage_backend(
    config: StorageConfig | None = None, **options: Any
) -> AsyncSQLiteStorageBackend:
    """Create a configured asynchronous SQLite backend, which is not opened yet.

    ``options`` are those of :class:`AsyncSQLiteStorageBackend`.
    """
    return AsyncSQLiteStorageBackend(_prepared_database(config), **options)


def _prepared_database(config: StorageConfig | None) -> str:
    """Return the configured database after creating its directory."""
    database_url = (config or StorageConfig()).database_url
    if not database_url.startswith("sqlite://"):
        Path(database_url).expanduser().absolute().parent.mkdir(parents=True, exist_ok=True)
    return database_url
