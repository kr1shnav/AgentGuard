"""Exceptions raised by AgentGuard framework integrations."""

from agentguard.core.exceptions import AgentGuardError, IntegrationError


class AdapterError(IntegrationError):
    """Raised when an adapter cannot be configured or operated."""


class UnsupportedFrameworkVersionError(AdapterError):
    """Raised when the installed framework version is unsupported."""


class MissingOptionalDependencyError(AdapterError):
    """Raised when an adapter's optional framework dependency is unavailable."""


__all__ = [
    "AdapterError",
    "AgentGuardError",
    "IntegrationError",
    "MissingOptionalDependencyError",
    "UnsupportedFrameworkVersionError",
]
