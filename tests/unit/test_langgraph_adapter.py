from uuid import uuid4

import pytest

from agentguard.core.enums import EventType
from agentguard.integrations.exceptions import (
    AdapterError,
    MissingOptionalDependencyError,
)
from agentguard.integrations.langgraph import LangGraphAdapter


class FakeService:
    def __init__(self) -> None:
        self.runs = []
        self.events = []

    def start_run(self, run) -> None:
        self.runs.append(run)

    def record_event(self, event):
        self.events.append(event)
        return event.model_copy(update={"sequence": len(self.events)})

    def complete_run(self, run) -> None:
        self.runs.append(run)

    def fail_run(self, run) -> None:
        self.runs.append(run)


class SyncGraph:
    def __init__(self, items, error=None) -> None:
        self.items = items
        self.error = error

    def stream(self, input, *, stream_mode):
        assert input == {"input": "value"}
        assert stream_mode == "updates"
        for item in self.items:
            yield item
        if self.error:
            raise self.error


class AsyncGraph:
    def __init__(self, items) -> None:
        self.items = items

    async def astream(self, input, *, stream_mode):
        assert input == {"input": "value"}
        assert stream_mode == "messages"
        for item in self.items:
            yield item


def test_adapter_configuration_capabilities_and_run_identity() -> None:
    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start(config={"agent_name": "weather", "stream_mode": "updates"})
    run_id = uuid4()
    handle = adapter.observe(SyncGraph([{"node": {"done": True}}]), run_id=run_id)

    handle.consume({"input": "value"})

    assert adapter.framework_name == "langgraph"
    assert adapter.supported_capabilities
    assert service.runs[0].id == run_id
    assert [event.event_type for event in service.events] == [
        EventType.RUN_STARTED,
        EventType.STEP_COMPLETED,
        EventType.RUN_COMPLETED,
    ]
    assert not handle.active


@pytest.mark.anyio
async def test_async_observation_forwards_messages() -> None:
    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start(config={"stream_mode": "messages"})
    handle = adapter.observe(
        AsyncGraph([({"content": "hi"}, {"langgraph_node": "model"})]), run_id=uuid4()
    )

    await handle.aconsume({"input": "value"})

    assert service.events[1].event_type == EventType.AGENT_MESSAGE
    assert service.events[-1].event_type == EventType.RUN_COMPLETED


def test_graph_errors_are_propagated_and_run_is_failed() -> None:
    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    handle = adapter.observe(SyncGraph([], RuntimeError("graph failed")), run_id=uuid4())

    with pytest.raises(RuntimeError, match="graph failed"):
        handle.consume({"input": "value"})

    assert service.events[-1].event_type == EventType.RUN_FAILED
    assert not handle.active


def test_missing_run_id_and_unsupported_modes_are_rejected() -> None:
    adapter = LangGraphAdapter(FakeService())
    with pytest.raises(AdapterError, match="run_id"):
        adapter.observe(SyncGraph([]))
    with pytest.raises(AdapterError, match="unsupported"):
        adapter.start(config={"stream_mode": "values"})


def test_missing_optional_dependency_has_original_cause(monkeypatch) -> None:
    import importlib

    real_import = importlib.import_module

    def missing(name, *args, **kwargs):
        if name == "langgraph":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(MissingOptionalDependencyError) as error:
        LangGraphAdapter.check_optional_dependency()
    assert isinstance(error.value.__cause__, ImportError)
