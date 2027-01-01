"""Application configuration for AgentGuard."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

DATABASE_URL_ENV = "AGENTGUARD_DATABASE_URL"
IN_MEMORY_DATABASE_URL = "sqlite:///:memory:"


def _default_database_path() -> Path:
    return Path.home() / ".agentguard" / "agentguard.sqlite"


def _configured_database_url() -> str | Path:
    return os.environ.get(DATABASE_URL_ENV) or _default_database_path()


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Validated configuration for the SQLite storage backend.

    An explicit ``database_url`` takes precedence over
    ``AGENTGUARD_DATABASE_URL``. A path without a URL scheme is accepted as a
    SQLite database path. Use :meth:`in_memory` for isolated test storage.
    """

    database_url: str | Path = field(default_factory=_configured_database_url)

    def __post_init__(self) -> None:
        normalized = self._normalize_database_url(self.database_url)
        object.__setattr__(self, "database_url", normalized)

    @classmethod
    def in_memory(cls) -> StorageConfig:
        """Create an explicit in-memory SQLite configuration."""
        return cls(IN_MEMORY_DATABASE_URL)

    @staticmethod
    def _normalize_database_url(value: str | Path) -> str:
        if isinstance(value, Path):
            if not str(value):
                raise ValueError("database path cannot be empty")
            return os.path.expanduser(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("database URL or path cannot be empty")

        database_url = value.strip()
        if "://" not in database_url:
            # A shell does not expand "~" in an environment variable or after "=".
            return os.path.expanduser(database_url)
        parsed = urlparse(database_url)
        if parsed.scheme != "sqlite":
            raise ValueError("only sqlite database URLs are supported")
        if database_url not in {"sqlite://", IN_MEMORY_DATABASE_URL} and not parsed.path:
            raise ValueError("sqlite database URL must include a path")
        if database_url == "sqlite:///:memory:" or database_url == "sqlite://":
            return database_url
        if not database_url.startswith("sqlite:///"):
            raise ValueError("sqlite database URL must use the sqlite:/// form")
        if parsed.path in {"", "/"}:
            raise ValueError("sqlite database URL must include a path")
        return database_url
