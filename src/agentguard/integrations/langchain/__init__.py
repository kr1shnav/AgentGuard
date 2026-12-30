"""Optional LangChain integration, importable without LangChain installed."""

from agentguard.integrations.langchain.compat import (
    SUPPORTED_VERSIONS,
    check_optional_dependency,
)

__all__ = ["SUPPORTED_VERSIONS", "check_optional_dependency"]
