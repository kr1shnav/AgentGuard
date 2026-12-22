"""Factories for configured AgentGuard storage backends."""

from __future__ import annotations

from pathlib import Path

from agentguard.config import StorageConfig
from agentguard.storage.protocol import StorageBackend
from agentguard.storage.sqlite import SQLiteStorageBackend


def create_storage_backend(config: StorageConfig | None = None) -> StorageBackend:
    """Create a configured SQLite backend with an independent lifecycle."""
    resolved = config or StorageConfig()
    database_url = resolved.database_url
    if not database_url.startswith("sqlite://"):
        Path(database_url).expanduser().absolute().parent.mkdir(parents=True, exist_ok=True)
    return SQLiteStorageBackend(database_url)
