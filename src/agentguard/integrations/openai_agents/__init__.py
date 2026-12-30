"""Optional OpenAI Agents SDK integration, importable without the SDK installed."""

from agentguard.integrations.openai_agents.compat import (
    SUPPORTED_VERSIONS,
    check_optional_dependency,
)

__all__ = ["SUPPORTED_VERSIONS", "check_optional_dependency"]
