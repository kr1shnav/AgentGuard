"""Optional OpenAI Agents SDK integration, importable without the SDK installed."""

from agentguard.integrations.openai_agents.adapter import (
    ObservedStream,
    OpenAIAgentsAdapter,
    OpenAIAgentsObservation,
)
from agentguard.integrations.openai_agents.compat import (
    SUPPORTED_VERSIONS,
    check_optional_dependency,
)
from agentguard.integrations.openai_agents.events import (
    AgentsEvent,
    Mechanism,
    Phase,
    StepKind,
)
from agentguard.integrations.openai_agents.exceptions import (
    OpenAIAgentsNormalizationError,
    OpenAIAgentsObservationError,
)
from agentguard.integrations.openai_agents.normalizer import (
    derive_step_id,
    normalize_agents_event,
)

__all__ = [
    "AgentsEvent",
    "Mechanism",
    "ObservedStream",
    "OpenAIAgentsAdapter",
    "OpenAIAgentsNormalizationError",
    "OpenAIAgentsObservation",
    "OpenAIAgentsObservationError",
    "Phase",
    "SUPPORTED_VERSIONS",
    "StepKind",
    "check_optional_dependency",
    "derive_step_id",
    "normalize_agents_event",
]
