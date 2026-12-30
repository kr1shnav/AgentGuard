import asyncio
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations import (
    REQUIRED_CAPABILITIES,
    Adapter,
    AdapterError,
    MissingOptionalDependencyError,
    ObservationHandle,
)
from agentguard.integrations.langchain import (
    CallbackKind,
    Component,
    LangChainAdapter,
    LangChainCallbackEvent,
    LangChainObservationError,
    derive_step_id,
)
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("langchain_core")

from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
from langchain_core.runnables import RunnableLambda


@pytest.fixture
def storage():
    with SQLiteStorageBackend() as backend:
        yield backend


@pytest.fixture
def service(storage):
    return TracingService(storage, TraceRecorder())


def observe(service, runnable, **config):
    adapter = LangChainAdapter(service)
    adapter.start(config=config)
    run_id = uuid4()
    return adapter.observe(runnable, run_id=run_id), run_id


def types(service, run_id):
    return [event.event_type for event in service.get_events(run_id)]


INCREMENT = RunnableLambda(lambda value: value + 1, name="increment")


def test_adapter_satisfies_public_contract(service) -> None:
    adapter = LangChainAdapter(service)
    handle = adapter.observe(INCREMENT, run_id=uuid4())

    assert isinstance(adapter, Adapter)
    assert isinstance(handle, ObservationHandle)
    assert adapter.framework_name == "langchain"
    assert adapter.framework_version[0].isdigit()
    assert REQUIRED_CAPABILITIES <= adapter.supported_capabilities


def test_invoke_records_a_complete_run(service) -> None:
    handle, run_id = observe(service, INCREMENT, agent_name="math")

    assert handle.invoke(1) == 2

    run = service.get_run(run_id)
    events = service.get_events(run_id)
    assert run.status is RunStatus.COMPLETED
    assert run.agent_name == "math"
    assert run.metadata["observation"] == {
        "failure_count": 0,
        "anomaly_count": 0,
        "incomplete_steps": [],
    }
    assert [event.event_type for event in events] == [
        EventType.RUN_STARTED,
        EventType.STEP_STARTED,
        EventType.STEP_COMPLETED,
        EventType.RUN_COMPLETED,
    ]
    assert [event.sequence for event in events] == [1, 2, 3, 4]
    assert events[1].payload["input"] == 1
    assert events[2].payload["output"] == 2
    assert events[2].payload["name"] == "increment"
    assert events[1].step_id == events[2].step_id
    assert not handle.active


def test_ainvoke_and_streams_record_runs(service) -> None:
    async def scenario() -> None:
        handle, run_id = observe(service, INCREMENT)
        assert await handle.ainvoke(1) == 2
        assert types(service, run_id)[-1] == EventType.RUN_COMPLETED

        handle, run_id = observe(service, INCREMENT)
        assert [chunk async for chunk in handle.astream(1)] == [2]
        assert types(service, run_id)[-1] == EventType.RUN_COMPLETED

    asyncio.run(scenario())
    handle, run_id = observe(service, INCREMENT)
    assert list(handle.stream(1)) == [2]
    assert types(service, run_id)[-1] == EventType.RUN_COMPLETED


def test_execution_error_is_recorded_and_propagated_unchanged(service) -> None:
    original = ValueError("boom")

    def explode(_):
        raise original

    handle, run_id = observe(service, RunnableLambda(explode))
    with pytest.raises(ValueError) as error:
        handle.invoke(1)

    assert error.value is original
    assert service.get_run(run_id).status is RunStatus.FAILED
    assert types(service, run_id)[-2:] == [EventType.STEP_FAILED, EventType.RUN_FAILED]
    assert service.get_events(run_id)[-1].payload["error"] == {
        "type": "ValueError",
        "message": "boom",
    }


def test_early_stream_close_cancels_the_run(service) -> None:
    def chunks(values):
        yield from range(3)

    handle, run_id = observe(service, RunnableLambda(lambda x: x) | chunks)
    stream = handle.stream(0)
    next(stream)
    assert handle.active
    stream.close()

    assert service.get_run(run_id).status is RunStatus.CANCELLED
    assert EventType.RUN_COMPLETED not in types(service, run_id)
    assert not handle.active


def test_uniterated_stream_starts_nothing(service, storage) -> None:
    handle, _ = observe(service, INCREMENT)
    handle.stream(1)
    assert storage.list_run_ids() == ()


@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_storage_failure_does_not_disturb_execution(service, monkeypatch, policy) -> None:
    record = service.record_event

    def failing(event):
        if event.event_type == EventType.STEP_STARTED:
            raise OSError("disk full")
        return record(event)

    monkeypatch.setattr(service, "record_event", failing)
    handle, run_id = observe(service, INCREMENT, on_observation_error=policy)

    if policy == "raise":
        with pytest.raises(LangChainObservationError) as error:
            handle.invoke(1)
        assert error.value.result == 2
        assert error.value.failures == handle.failures
        assert isinstance(error.value.__cause__, OSError)
        assert "disk full" not in str(error.value)
    else:
        assert handle.invoke(1) == 2

    assert [str(failure) for failure in handle.failures] == ["disk full"]
    run = service.get_run(run_id)
    assert run.status is RunStatus.COMPLETED
    assert run.metadata["observation"]["failure_count"] == 1


def test_execution_error_wins_over_observation_failure(service, monkeypatch) -> None:
    record = service.record_event

    def failing(event):
        if event.event_type == EventType.STEP_FAILED:
            raise OSError("disk full")
        return record(event)

    monkeypatch.setattr(service, "record_event", failing)
    handle, _ = observe(service, RunnableLambda(lambda value: 1 / value))
    with pytest.raises(ZeroDivisionError) as error:
        handle.invoke(0)
    assert "1 observation failure" in error.value.__notes__[0]


def test_failure_to_start_prevents_execution(service, monkeypatch) -> None:
    calls = []

    def failing(event):
        raise OSError("disk full")

    monkeypatch.setattr(service, "record_event", failing)
    handle, run_id = observe(service, RunnableLambda(calls.append))
    with pytest.raises(OSError, match="disk full"):
        handle.invoke(1)

    assert calls == []
    assert service.get_run(run_id).status is RunStatus.FAILED
    assert not handle.active


def test_failure_to_persist_completion_is_surfaced(service, monkeypatch) -> None:
    def failing(run):
        raise OSError("disk full")

    monkeypatch.setattr(service, "complete_run", failing)
    handle, _ = observe(service, INCREMENT)
    with pytest.raises(LangChainObservationError) as error:
        handle.invoke(1)
    assert error.value.result == 2


def test_handles_are_single_use_and_close_is_idempotent(service) -> None:
    handle, _ = observe(service, INCREMENT)
    handle.invoke(1)
    with pytest.raises(AdapterError, match="reused"):
        handle.invoke(1)
    handle.close()
    handle.close()

    handle, _ = observe(service, INCREMENT)
    handle.close()
    with pytest.raises(AdapterError, match="closed"):
        handle.invoke(1)


def test_close_during_execution_cancels_run_but_not_execution(service) -> None:
    def work(value):
        handle.close()
        return value + 1

    handle, run_id = observe(service, RunnableLambda(work))
    assert handle.invoke(1) == 2

    run = service.get_run(run_id)
    assert run.status is RunStatus.CANCELLED
    assert len(run.metadata["observation"]["incomplete_steps"]) == 1
    assert handle.late_event_count == 1
    assert types(service, run_id) == [EventType.RUN_STARTED, EventType.STEP_STARTED]


def test_inconsistent_callbacks_are_counted_not_recorded(service) -> None:
    def work(value):
        now = service.get_events(run_id)[0].timestamp
        handle._on_event(LangChainCallbackEvent(CallbackKind.CHAIN_END, uuid4(), now))
        start = LangChainCallbackEvent(
            CallbackKind.TOOL_START, uuid4(), now, component=Component.TOOL
        )
        handle._on_event(start)
        handle._on_event(start)
        return value

    handle, run_id = observe(service, RunnableLambda(work))
    handle.invoke(1)

    observation = service.get_run(run_id).metadata["observation"]
    assert observation["anomaly_count"] == handle.anomaly_count == 2
    assert [step["step_kind"] for step in observation["incomplete_steps"]] == ["tool"]


@pytest.mark.parametrize("wrap", [lambda h: [h], lambda h: CallbackManager([h])])
def test_caller_config_is_merged_and_not_mutated(service, wrap) -> None:
    class Recorder(BaseCallbackHandler):
        starts = 0

        def on_chain_start(self, *args, **kwargs):
            self.starts += 1

    user = Recorder()
    config = {"callbacks": wrap(user), "tags": ["call"]}
    handle, run_id = observe(
        service, INCREMENT, runnable_config={"tags": ["base"], "metadata": {"tenant": "a"}}
    )
    handle.invoke(1, config)

    assert user.starts == 1
    callbacks = config["callbacks"]
    assert len(callbacks if isinstance(callbacks, list) else callbacks.handlers) == 1
    started = service.get_events(run_id)[1].payload
    assert started["tags"] == ["call"]
    assert started["metadata"]["tenant"] == "a"


def test_capture_io_false_omits_content(service, storage) -> None:
    def explode(value):
        raise ValueError(f"secret {value}")

    handle, run_id = observe(service, RunnableLambda(explode), capture_io=False)
    with pytest.raises(ValueError):
        handle.invoke("token")
    text = " ".join(event.model_dump_json() for event in service.get_events(run_id))
    assert "secret" not in text
    assert "token" not in text


@pytest.mark.parametrize(
    "config",
    [
        {"unknown": 1},
        {"agent_name": " "},
        {"runnable_config": []},
        {"capture_io": "no"},
        {"on_observation_error": "ignore"},
    ],
)
def test_invalid_configuration_is_rejected(service, config) -> None:
    with pytest.raises(AdapterError):
        LangChainAdapter(service).start(config=config)


def test_observe_validates_its_arguments(service, monkeypatch) -> None:
    adapter = LangChainAdapter(service)
    with pytest.raises(AdapterError, match="run_id"):
        adapter.observe(INCREMENT)
    with pytest.raises(AdapterError, match="Runnable"):
        adapter.observe(object(), run_id=uuid4())
    adapter.close()
    with pytest.raises(AdapterError, match="closed"):
        adapter.observe(INCREMENT, run_id=uuid4())
    adapter.start()

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr("importlib.import_module", missing)
    with pytest.raises(MissingOptionalDependencyError):
        adapter.observe(INCREMENT, run_id=uuid4())


def test_invalid_callbacks_do_not_start_a_run(service, storage) -> None:
    handle, _ = observe(service, INCREMENT)
    with pytest.raises(AdapterError, match="callbacks"):
        handle.invoke(1, {"callbacks": object()})
    assert storage.list_run_ids() == ()


def test_normalize_uses_adapter_configuration(service) -> None:
    from datetime import datetime, timezone

    adapter = LangChainAdapter(service)
    adapter.start(config={"capture_io": False})
    run_id, source_id = uuid4(), uuid4()
    event = adapter.normalize(
        LangChainCallbackEvent(
            CallbackKind.CHAIN_START, source_id, datetime.now(timezone.utc), data="secret"
        ),
        run_id=run_id,
    )
    assert event.step_id == derive_step_id(run_id, source_id)
    assert "input" not in event.payload


def test_durations_are_measured(service) -> None:
    handle, run_id = observe(service, INCREMENT)
    handle.invoke(1)
    (end,) = [e for e in service.get_events(run_id) if e.event_type == EventType.STEP_COMPLETED]
    step = end.payload["timing"]
    run = service.get_run(run_id).metadata["timing"]
    assert set(step) == set(run) == {"duration_seconds"}
    assert 0 <= step["duration_seconds"] <= run["duration_seconds"]


def test_observation_error_names_the_framework() -> None:
    error = LangChainObservationError([OSError("secret"), OSError()], "result")
    assert str(error) == "2 LangChain observation failure(s): OSError"
    assert error.result == "result"
