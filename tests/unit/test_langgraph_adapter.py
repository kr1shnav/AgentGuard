from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations.exceptions import (
    AdapterError,
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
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

    def complete_run(self, run):
        updated = run.model_copy(update={"status": RunStatus.COMPLETED})
        self.runs.append(updated)
        return updated

    def fail_run(self, run):
        updated = run.model_copy(update={"status": RunStatus.FAILED})
        self.runs.append(updated)
        return updated

    def cancel_run(self, run):
        updated = run.model_copy(update={"status": RunStatus.CANCELLED})
        self.runs.append(updated)
        return updated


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
        adapter.start(config={"stream_mode": "events"})


def test_public_normalize_accepts_raw_single_mode_items() -> None:
    adapter = LangGraphAdapter(FakeService())
    adapter.start(config={"stream_mode": "messages"})
    run_id = uuid4()

    event = adapter.normalize(
        ({"content": "hi"}, {"langgraph_node": "model"}),
        run_id=run_id,
    )

    assert event.run_id == run_id
    assert event.event_type == EventType.AGENT_MESSAGE


def test_public_normalize_accepts_documented_multi_mode_items() -> None:
    adapter = LangGraphAdapter(FakeService())
    adapter.start(config={"stream_mode": ["updates", "messages"]})
    run_id = uuid4()

    event = adapter.normalize(
        ("updates", {"node": {"done": True}}),
        run_id=run_id,
    )

    assert event.run_id == run_id
    assert event.event_type == EventType.STEP_COMPLETED


def test_tuple_multi_mode_configuration_is_forwarded_and_normalized() -> None:
    class TupleModeGraph:
        def stream(self, input, *, stream_mode):
            assert stream_mode == ("updates", "messages")
            yield ("updates", {"node": {"done": True}})

    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start(config={"stream_mode": ("updates", "messages")})
    observation = adapter.observe(TupleModeGraph(), run_id=uuid4())

    observation.consume({"input": "value"})

    assert service.events[1].event_type == EventType.STEP_COMPLETED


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


def test_optional_dependency_rejects_untested_version(monkeypatch) -> None:
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.6.10")

    with pytest.raises(UnsupportedFrameworkVersionError, match="unsupported LangGraph version"):
        LangGraphAdapter.check_optional_dependency()


def test_optional_dependency_accepts_verified_version(monkeypatch) -> None:
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.6.11")

    LangGraphAdapter.check_optional_dependency()


def test_repeated_close_and_consuming_after_close_are_safe() -> None:
    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(SyncGraph([]), run_id=uuid4())

    observation.close()
    observation.close()
    with pytest.raises(AdapterError, match="closed"):
        observation.consume({"input": "value"})


def test_close_during_consumption_remains_cancelled_without_success_event() -> None:
    service = FakeService()

    class CloseDuringStream:
        def stream(self, input, *, stream_mode):
            yield {"node": {"first": True}}
            observation.close()
            yield {"node": {"second": True}}

    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(CloseDuringStream(), run_id=uuid4())

    observation.consume({"input": "value"})

    assert service.runs[-1].status is RunStatus.CANCELLED
    assert [event.event_type for event in service.events] == [
        EventType.RUN_STARTED,
        EventType.STEP_COMPLETED,
    ]
    assert not observation.active


def test_normalization_failure_records_one_failure_and_preserves_cause() -> None:
    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start(config={"stream_mode": "updates"})
    observation = adapter.observe(SyncGraph([{"bad": object()}]), run_id=uuid4())

    with pytest.raises(Exception) as error:
        observation.consume({"input": "value"})

    assert "serializable" in str(error.value)
    assert [event.event_type for event in service.events].count(EventType.RUN_FAILED) == 1


def test_persistence_failure_is_not_silently_swallowed() -> None:
    class FailingService(FakeService):
        def record_event(self, event):
            if event.event_type == EventType.STEP_COMPLETED:
                raise OSError("storage unavailable")
            return super().record_event(event)

    service = FailingService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(SyncGraph([{"node": {}}]), run_id=uuid4())

    with pytest.raises(OSError, match="storage unavailable"):
        observation.consume({"input": "value"})


def test_startup_failure_enters_failure_cleanup() -> None:
    class FailingStartService(FakeService):
        def start_run(self, run):
            raise OSError("run persistence unavailable")

    service = FailingStartService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(SyncGraph([]), run_id=uuid4())

    with pytest.raises(OSError, match="run persistence unavailable"):
        observation.consume({"input": "value"})

    assert not observation.active


def test_terminal_lifecycle_failure_is_recovered_as_run_failure() -> None:
    class FailingCompletionService(FakeService):
        def complete_run(self, run):
            raise OSError("completion persistence unavailable")

    service = FailingCompletionService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(SyncGraph([]), run_id=uuid4())

    with pytest.raises(OSError, match="completion persistence unavailable"):
        observation.consume({"input": "value"})

    assert service.runs[-1].status is RunStatus.FAILED
    assert service.events[-1].event_type == EventType.RUN_FAILED


def test_stream_cleanup_failure_does_not_replace_graph_failure() -> None:
    class FailingStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise RuntimeError("graph failed")

        def close(self):
            raise OSError("stream close failed")

    class Graph:
        def stream(self, input, *, stream_mode):
            return FailingStream()

    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(Graph(), run_id=uuid4())

    with pytest.raises(RuntimeError, match="graph failed") as error:
        observation.consume({"input": "value"})

    assert isinstance(error.value.__cause__, OSError)


def test_observation_rejects_concurrent_consumers() -> None:
    entered = Event()
    release = Event()

    class BlockingGraph:
        def stream(self, input, *, stream_mode):
            entered.set()
            release.wait(timeout=5)
            yield {"node": {"done": True}}

    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(BlockingGraph(), run_id=uuid4())

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(observation.consume, {"input": "value"})
        assert entered.wait(timeout=5)
        second = executor.submit(observation.consume, {"input": "value"})
        with pytest.raises(AdapterError, match="already active"):
            second.result()
        release.set()
        first.result()

    assert [event.event_type for event in service.events].count(EventType.RUN_STARTED) == 1


@pytest.mark.anyio
async def test_async_cancellation_cancels_run_and_closes_generator() -> None:
    import asyncio

    started = asyncio.Event()
    closed = 0

    class CancellableStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            started.set()
            await asyncio.sleep(10)
            raise StopAsyncIteration

        async def aclose(self):
            nonlocal closed
            closed += 1

    class CancellableGraph:
        def astream(self, input, *, stream_mode):
            return CancellableStream()

    service = FakeService()
    adapter = LangGraphAdapter(service)
    adapter.start()
    observation = adapter.observe(CancellableGraph(), run_id=uuid4())
    task = asyncio.create_task(observation.aconsume({"input": "value"}))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert not observation.active
    assert closed == 1
