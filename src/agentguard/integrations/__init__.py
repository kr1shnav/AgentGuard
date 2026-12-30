"""Framework-independent contracts for optional AgentGuard integrations."""

from agentguard.integrations.capabilities import (
    REQUIRED_CAPABILITIES,
    AdapterCapability,
)
from agentguard.integrations.exceptions import (
    AdapterError,
    MissingOptionalDependencyError,
    ObservationError,
    UnsupportedFrameworkVersionError,
)
from agentguard.integrations.protocols import Adapter, ObservationHandle

__all__ = [
    "Adapter",
    "AdapterCapability",
    "AdapterError",
    "MissingOptionalDependencyError",
    "ObservationError",
    "ObservationHandle",
    "REQUIRED_CAPABILITIES",
    "UnsupportedFrameworkVersionError",
]
