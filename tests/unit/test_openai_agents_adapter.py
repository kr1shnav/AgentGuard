import asyncio
from contextlib import aclosing
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations import (
    REQUIRED_CAPABILITIES,
    Adapter,
    AdapterError,
    ObservationHandle,
)
from agentguard.integrations.openai_agents import (
    AgentsEvent,
    Mechanism,
    OpenAIAgentsAdapter,
    OpenAIAgentsObservationError,
    Phase,
    StepKind,
)
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("agents")

from agents import (
    Agent,
    MaxTurnsExceeded,
    RunHooks,
    function_tool,
    get_trace_processors,
    set_trace_processors,
)
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call


@pytest.fixture(autouse=True)
def no_export():
    """Remove the SDK's exporter, and check that observations clean up."""
    before = get_trace_processors()
    set_trace_processors([])
    yield
    left = get_trace_processors()
    set_trace_processors(list(before))
    assert left == ()


@pytest.fixture
def service():
    with SQLiteStorageBackend() as backend:
        yield TracingService(backend, TraceRecorder())


@function_tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def make_agent(*steps, **options) -> Agent:
    steps = steps or ([assistant_message("done")],)
    return Agent(name="Helper", model=ScriptedModel(list(steps), emit_traces=True), **options)


def tool_agent() -> Agent:
    return make_agent(
        [function_call("add", {"a": 2, "b": 3}, call_id="call-1")],
        [assistant_message("5")],
        tools=[add],
    )


def observe(service, agent, **config):
    adapter = OpenAIAgentsAdapter(service)
    adapter.start(config=config)
    run_id = uuid4()
    return adapter.observe(agent, run_id=run_id), run_id


def types(service, run_id):
    return [event.event_type for event in service.get_events(run_id)]


TOOL_RUN = [
    "run_started",
    "step_started",
    "llm_started",
    "llm_completed",
    "tool_started",
    "tool_completed",
    "llm_started",
    "llm_completed",
    "step_completed",
    "run_completed",
]


def test_adapter_satisfies_public_contract(service) -> None:
    adapter = OpenAIAgentsAdapter(service)
    handle = adapter.observe(make_agent(), run_id=uuid4())
    assert isinstance(adapter, Adapter)
    assert isinstance(handle, ObservationHandle)
    assert adapter.supported_capabilities >= REQUIRED_CAPABILITIES
    assert not handle.active


async def consume(stream):
    return [event async for event in stream.stream_events()]


@pytest.mark.parametrize("mode", ["run", "run_sync", "run_streamed"])
def test_each_mode_records_the_same_complete_run(service, mode) -> None:
    handle, run_id = observe(service, tool_agent())

    async def streamed():
        stream = handle.run_streamed("2+3?")
        assert await consume(stream)
        return stream.result

    if mode == "run_sync":
        result = handle.run_sync("2+3?")
    else:
        result = asyncio.run(handle.run("2+3?") if mode == "run" else streamed())

    assert result.final_output == "5"
    assert types(service, run_id) == TOOL_RUN
    run = service.get_run(run_id)
    assert run.status is RunStatus.COMPLETED
    assert run.agent_name == "Helper"
    assert run.metadata["framework"] == "openai-agents"
    assert run.metadata["timing"]["duration_seconds"] > 0
    assert run.metadata["observation"] == {
        "failure_count": 0,
        "anomaly_count": 0,
        "incomplete_steps": [],
    }
    assert [event.sequence for event in service.get_events(run_id)] == list(range(1, 11))
    assert not handle.active
    assert handle.late_event_count == 0


@pytest.mark.parametrize("streamed", [False, True])
def test_error_is_recorded_and_raised_unchanged(service, streamed) -> None:
    agent = make_agent([function_call("add", {"a": 1, "b": 1}, call_id="c")], tools=[add])
    handle, run_id = observe(service, agent)

    async def main():
        if streamed:
            await consume(handle.run_streamed("x", max_turns=1))
        else:
            await handle.run("x", max_turns=1)

    with pytest.raises(MaxTurnsExceeded):
        asyncio.run(main())
    assert service.get_run(run_id).status is RunStatus.FAILED
    terminal = service.get_events(run_id)[-1]
    assert terminal.event_type == EventType.RUN_FAILED
    assert terminal.payload["error"]["type"].endswith("MaxTurnsExceeded")


def test_model_error_marks_the_model_call_failed(service) -> None:
    handle, run_id = observe(service, make_agent(ModelStep.raise_error(ValueError("no model"))))
    with pytest.raises(ValueError, match="no model"):
        handle.run_sync("x")
    assert types(service, run_id)[-3:] == ["llm_failed", "step_failed", "run_failed"]


@pytest.fixture
def waiting():
    """Return an agent whose tool waits, with its started and release events."""
    started, release = asyncio.Event(), asyncio.Event()

    @function_tool
    async def wait() -> str:
        started.set()
        await release.wait()
        return "released"

    agent = make_agent(
        [function_call("wait", {}, call_id="c")], [assistant_message("ok")], tools=[wait]
    )
    return agent, started, release


def test_task_cancellation_cancels_the_run(service, waiting) -> None:
    agent, started, _ = waiting
    handle, run_id = observe(service, agent)

    async def main():
        task = asyncio.create_task(handle.run("x"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert service.get_run(run_id).status is RunStatus.CANCELLED
    assert "run_failed" not in types(service, run_id)


@pytest.mark.parametrize("mode", ["immediate", "after_turn"])
def test_stopped_stream_is_cancelled(service, waiting, mode) -> None:
    agent, started, release = waiting
    handle, run_id = observe(service, agent)

    async def main():
        stream = handle.run_streamed("x")

        async def stop():
            await started.wait()
            stream.result.cancel(mode)
            release.set()

        stopper = asyncio.create_task(stop())
        await consume(stream)
        await stopper
        assert stream.result.final_output is None

    asyncio.run(main())
    assert service.get_run(run_id).status is RunStatus.CANCELLED
    assert not handle.active


def test_abandoned_stream_is_recorded_until_the_execution_ends(service) -> None:
    handle, run_id = observe(service, tool_agent())

    async def main():
        stream = handle.run_streamed("x")
        async with aclosing(stream.stream_events()) as events:
            async for _ in events:
                break
        await stream.result.run_loop_task
        await asyncio.sleep(0)

    asyncio.run(main())
    assert types(service, run_id) == TOOL_RUN
    assert service.get_run(run_id).status is RunStatus.COMPLETED


def test_stream_never_iterated_is_cancelled_by_close(service) -> None:
    handle, run_id = observe(service, make_agent())

    async def main():
        stream = handle.run_streamed("x")
        await stream.result.run_loop_task
        assert handle.active
        handle.close()

    asyncio.run(main())
    assert service.get_run(run_id).status is RunStatus.CANCELLED


def test_pending_approval_completes_an_interrupted_run(service) -> None:
    @function_tool(needs_approval=True)
    def delete() -> str:
        """Delete everything."""
        raise AssertionError("must not run")

    agent = make_agent([function_call("delete", {}, call_id="c")], tools=[delete])
    handle, run_id = observe(service, agent)
    result = handle.run_sync("x")
    assert result.interruptions
    assert service.get_run(run_id).status is RunStatus.COMPLETED
    assert service.get_events(run_id)[-1].payload["interrupted"] is True


def test_replaced_processors_are_reported(service) -> None:
    class Replace(RunHooks):
        async def on_agent_start(self, context, agent):
            set_trace_processors([])

    handle, run_id = observe(service, make_agent())
    assert handle.run_sync("x", hooks=Replace()).final_output == "done"
    assert handle.anomaly_count == 1
    assert service.get_run(run_id).metadata["observation"]["anomaly_count"] == 1


def test_storage_failure_is_raised_with_the_result(service, monkeypatch) -> None:
    record = service.record_event

    def failing(event):
        if event.event_type == EventType.LLM_COMPLETED:
            raise OSError("disk full")
        return record(event)

    monkeypatch.setattr(service, "record_event", failing)
    handle, run_id = observe(service, make_agent())
    with pytest.raises(OpenAIAgentsObservationError) as error:
        handle.run_sync("x")
    assert error.value.result.final_output == "done"
    assert [type(failure) for failure in handle.failures] == [OSError]
    assert service.get_run(run_id).status is RunStatus.COMPLETED

    handle, _ = observe(service, make_agent(), on_observation_error="warn")
    assert handle.run_sync("x").final_output == "done"
    assert len(handle.failures) == 1


def test_execution_error_wins_over_observation_failure(service, monkeypatch) -> None:
    handle, _ = observe(service, make_agent(ModelStep.raise_error(ValueError("boom"))))

    def failing(run):
        raise OSError("disk full")

    monkeypatch.setattr(service, "fail_run", failing)
    with pytest.raises(ValueError, match="boom") as error:
        handle.run_sync("x")
    assert "observation failure" in error.value.__notes__[0]


def test_failure_to_start_prevents_the_execution(service, monkeypatch) -> None:
    def failing(run):
        raise OSError("disk full")

    monkeypatch.setattr(service, "start_run", failing)
    agent = make_agent()
    handle, _ = observe(service, agent)
    with pytest.raises(OSError):
        handle.run_sync("x")
    assert not agent.model.calls


def test_handle_is_single_use_and_run_id_is_not_overwritten(service) -> None:
    handle, run_id = observe(service, make_agent())
    handle.run_sync("x")
    with pytest.raises(AdapterError, match="reused"):
        handle.run_sync("x")
    other = OpenAIAgentsAdapter(service).observe(make_agent(), run_id=run_id)
    with pytest.raises(AdapterError, match="already stored"):
        other.run_sync("x")
    closed, _ = observe(service, make_agent())
    closed.close()
    with pytest.raises(AdapterError, match="closed"):
        closed.run_sync("x")


def test_invalid_use_is_rejected(service) -> None:
    adapter = OpenAIAgentsAdapter(service)
    with pytest.raises(AdapterError, match="run_id"):
        adapter.observe(make_agent())
    with pytest.raises(AdapterError, match="Agent"):
        adapter.observe(object(), run_id=uuid4())
    for options in ({"agent_name": " "}, {"capture_io": 1}, {"on_observation_error": "x"}):
        with pytest.raises(AdapterError):
            adapter.start(config=options)
    with pytest.raises(AdapterError, match="unsupported.*other"):
        adapter.start(config={"other": 1})
    adapter.close()
    with pytest.raises(AdapterError, match="closed"):
        adapter.observe(make_agent(), run_id=uuid4())


def test_configuration_is_applied(service) -> None:
    handle, run_id = observe(service, make_agent(), agent_name="custom", capture_io=False)
    handle.run_sync("secret question")
    assert service.get_run(run_id).agent_name == "custom"
    assert "secret question" not in service.get_trace(run_id).model_dump_json()

    adapter = OpenAIAgentsAdapter(service)
    adapter.start(config={"capture_io": False})
    event = AgentsEvent(
        phase=Phase.STARTED,
        kind=StepKind.TOOL,
        source_id="s",
        timestamp=datetime.now(timezone.utc),
        mechanism=Mechanism.HOOK,
        input="secret",
    )
    assert "input" not in adapter.normalize(event, run_id=uuid4()).payload
