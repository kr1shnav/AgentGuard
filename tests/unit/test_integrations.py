from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from agentguard import Adapter, AdapterCapability, ObservationHandle
from agentguard.core.exceptions import AgentGuardError, IntegrationError
from agentguard.core.models import TraceEvent
from agentguard.integrations import (
    REQUIRED_CAPABILITIES,
    AdapterError,
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
)


class FakeHandle:
    def __init__(self) -> None:
        self.active = True

    def close(self) -> None:
        self.active = False


class FakeAdapter:
    framework_name = "fake"
    framework_version = "1.2.3"
    supported_capabilities = frozenset(
        {AdapterCapability.RUN_LIFECYCLE, AdapterCapability.TOOL_EVENTS}
    )

    def start(self, *, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    def observe(self, execution: Any, *, run_id: UUID | None = None) -> FakeHandle:
        self.execution = execution
        self.run_id = run_id or uuid4()
        return FakeHandle()

    def normalize(self, source_event: Any, *, run_id: UUID) -> TraceEvent:
        return TraceEvent(
            run_id=run_id,
            sequence=0,
            event_type="custom",
            timestamp=datetime.now(timezone.utc),
            payload={"source": source_event},
        )

    def close(self) -> None:
        self.closed = True


def test_protocols_are_importable_and_structurally_compatible() -> None:
    adapter = FakeAdapter()
    handle = adapter.observe(object())

    assert isinstance(adapter, Adapter)
    assert isinstance(handle, ObservationHandle)
    assert adapter.framework_name == "fake"
    assert adapter.framework_version == "1.2.3"


def test_capabilities_distinguish_required_and_optional_features() -> None:
    assert REQUIRED_CAPABILITIES == frozenset({AdapterCapability.RUN_LIFECYCLE})
    assert AdapterCapability.TOOL_EVENTS in FakeAdapter.supported_capabilities
    assert AdapterCapability.STREAMING_EVENTS not in FakeAdapter.supported_capabilities


def test_observation_handle_closes_and_reports_state() -> None:
    handle = FakeHandle()
    assert handle.active
    handle.close()
    assert not handle.active


def test_exception_hierarchy_is_minimal_and_preserves_agentguard_base() -> None:
    assert issubclass(IntegrationError, AgentGuardError)
    assert issubclass(AdapterError, IntegrationError)
    assert issubclass(UnsupportedFrameworkVersionError, AdapterError)
    assert issubclass(MissingOptionalDependencyError, AdapterError)


def test_public_exports_do_not_require_framework_packages() -> None:
    adapter = FakeAdapter()
    event = adapter.normalize("source", run_id=uuid4())
    assert event.event_type == "custom"
