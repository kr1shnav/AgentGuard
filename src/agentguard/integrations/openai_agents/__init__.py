"""Optional OpenAI Agents SDK integration, importable without the SDK installed."""

from agentguard.integrations.openai_agents.compat import (
    SUPPORTED_VERSIONS,
    check_optional_dependency,
)
from agentguard.integrations.openai_agents.exceptions import (
    OpenAIAgentsNormalizationError,
    OpenAIAgentsObservationError,
)

__all__ = [
    "OpenAIAgentsNormalizationError",
    "OpenAIAgentsObservationError",
    "SUPPORTED_VERSIONS",
    "check_optional_dependency",
]
