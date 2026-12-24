"""Framework-independent protocols for AgentGuard integrations."""

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from agentguard.core.models import TraceEvent
from agentguard.integrations.capabilities import AdapterCapability


@runtime_checkable
class ObservationHandle(Protocol):
    """Lifecycle handle for one active framework observation."""

    @property
    def active(self) -> bool: ...

    def close(self) -> None: ...


@runtime_checkable
class Adapter(Protocol):
    """Common contract implemented by framework-specific adapters."""

    @property
    def framework_name(self) -> str: ...

    @property
    def framework_version(self) -> str: ...

    @property
    def supported_capabilities(self) -> frozenset[AdapterCapability]: ...

    def start(self, *, config: Mapping[str, Any] | None = None) -> None: ...

    def observe(self, execution: Any, *, run_id: UUID | None = None) -> ObservationHandle: ...

    def normalize(self, source_event: Any, *, run_id: UUID) -> TraceEvent: ...

    def close(self) -> None: ...
