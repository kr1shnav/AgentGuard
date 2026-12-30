"""Exceptions raised by AgentGuard framework integrations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentguard.core.exceptions import AgentGuardError, IntegrationError


class AdapterError(IntegrationError):
    """Raised when an adapter cannot be configured or operated."""


class UnsupportedFrameworkVersionError(AdapterError):
    """Raised when the installed framework version is unsupported."""


class MissingOptionalDependencyError(AdapterError):
    """Raised when an adapter's optional framework dependency is unavailable."""


class ObservationError(AdapterError):
    """Raised when an execution succeeded but could not be observed completely.

    ``result`` holds the return value of the execution, so it is not lost. It
    may be ``None`` for streams, whose items were already delivered.
    """

    _framework_label: str | None = None

    def __init__(self, failures: Sequence[Exception], result: Any = None) -> None:
        kinds = ", ".join(sorted({type(failure).__name__ for failure in failures}))
        label = f"{self._framework_label} " if self._framework_label else ""
        super().__init__(f"{len(failures)} {label}observation failure(s): {kinds}")
        self.failures = tuple(failures)
        self.result = result


__all__ = [
    "AdapterError",
    "AgentGuardError",
    "IntegrationError",
    "MissingOptionalDependencyError",
    "ObservationError",
    "UnsupportedFrameworkVersionError",
]
