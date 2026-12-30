"""Optional LangChain integration, importable without LangChain installed."""

from agentguard.integrations.langchain.adapter import LangChainAdapter, LangChainObservation
from agentguard.integrations.langchain.compat import (
    SUPPORTED_VERSIONS,
    check_optional_dependency,
)
from agentguard.integrations.langchain.events import (
    CallbackKind,
    Component,
    LangChainCallbackEvent,
)
from agentguard.integrations.langchain.exceptions import (
    LangChainNormalizationError,
    LangChainObservationError,
)
from agentguard.integrations.langchain.normalizer import (
    derive_step_id,
    normalize_callback_event,
)

__all__ = [
    "SUPPORTED_VERSIONS",
    "CallbackKind",
    "Component",
    "LangChainAdapter",
    "LangChainCallbackEvent",
    "LangChainNormalizationError",
    "LangChainObservation",
    "LangChainObservationError",
    "check_optional_dependency",
    "derive_step_id",
    "normalize_callback_event",
]
