"""LangGraph normalization errors."""

from agentguard.integrations.exceptions import AdapterError


class LangGraphNormalizationError(AdapterError):
    """Raised when a public LangGraph stream item cannot be normalized."""


class UnsupportedStreamModeError(LangGraphNormalizationError):
    """Raised when a stream mode has no supported normalization mapping."""
