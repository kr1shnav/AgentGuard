"""Exceptions raised at the AgentGuard storage boundary."""

from agentguard.core.exceptions import AgentGuardError


class StorageError(AgentGuardError):
    """Base exception for storage backend failures."""


class StorageNotFoundError(StorageError):
    """Raised when a requested stored record or history does not exist."""
