"""LangChain integration errors."""

from agentguard.integrations.exceptions import AdapterError, ObservationError


class LangChainNormalizationError(AdapterError):
    """Raised when a callback record has no valid identity to normalize."""


class LangChainObservationError(ObservationError):
    """Raised when a LangChain execution succeeded but was not observed completely."""

    _framework_label = "LangChain"
