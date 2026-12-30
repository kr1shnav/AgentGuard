"""Exceptions raised at the AgentGuard storage boundary."""

from agentguard.core.exceptions import AgentGuardError


class StorageError(AgentGuardError):
    """Base exception for storage backend failures."""


class StorageNotFoundError(StorageError):
    """Raised when a requested stored record or history does not exist."""


class TransientStorageError(StorageError):
    """Raised when an operation failed without effect and may succeed if repeated.

    The database was busy or locked, and the transaction was rolled back.
    """
