"""LangChain integration errors."""

from agentguard.integrations.exceptions import AdapterError


class LangChainNormalizationError(AdapterError):
    """Raised when a callback record has no valid identity to normalize."""
