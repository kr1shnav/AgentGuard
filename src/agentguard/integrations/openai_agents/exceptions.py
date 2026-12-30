"""OpenAI Agents SDK integration errors."""

from agentguard.integrations.exceptions import AdapterError, ObservationError


class OpenAIAgentsNormalizationError(AdapterError):
    """Raised when an observed record has no valid identity to normalize."""


class OpenAIAgentsObservationError(ObservationError):
    """Raised when an SDK execution succeeded but was not observed completely."""

    _framework_label = "OpenAI Agents"
