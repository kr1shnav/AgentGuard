"""Exceptions raised by the AgentGuard core domain."""


class AgentGuardError(Exception):
    """Base exception for AgentGuard errors."""


class ValidationError(AgentGuardError):
    """AgentGuard-specific validation error."""


class RunNotFoundError(AgentGuardError):
    """Raised when an agent run cannot be found."""


class TraceNotFoundError(AgentGuardError):
    """Raised when a trace cannot be found."""


class IntegrationError(AgentGuardError):
    """Raised when an integration cannot capture or normalize an event."""


class InvalidStateTransitionError(AgentGuardError):
    """Raised when a lifecycle transition is not allowed from the current state."""
