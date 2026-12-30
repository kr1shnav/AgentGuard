import asyncio
from collections.abc import Awaitable, Callable, Iterator
from typing import Any
from uuid import UUID, uuid4

import pytest

agents = pytest.importorskip("agents")

from agents import (  # noqa: E402
    Agent,
    AgentHooks,
    ComputerTool,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    ModelSettings,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    RunHooks,
    Runner,
    UserError,
    custom_span,
    function_tool,
    generation_span,
    input_guardrail,
    output_guardrail,
    trace,
)
from agents.retry import ModelRetrySettings  # noqa: E402
from agents.testing import (  # noqa: E402
    ModelStep,
    ScriptedModel,
    assistant_message,
    function_call,
)
from agents.tracing import get_trace_processors, set_trace_processors  # noqa: E402
from agents.usage import Usage  # noqa: E402

import agentguard.integrations.openai_agents.capture as capture_module  # noqa: E402
from agentguard.integrations.openai_agents.capture import RunCapture  # noqa: E402
from agentguard.integrations.openai_agents.events import (  # noqa: E402
    MISSING,
    AgentsEvent,
    Mechanism,
    Phase,
    StepKind,
)
from agentguard.integrations.openai_agents.normalizer import normalize_agents_event  # noqa: E402

NO_TRACING = RunConfig(tracing_disabled=True)


@pytest.fixture(autouse=True)
def no_export() -> Iterator[None]:
    before = get_trace_processors()
    set_trace_processors([])
    yield
    set_trace_processors(list(before))


class Observed:
    """A capture with its records and the outcome of the run it observed."""

    def __init__(self, sink: Callable[[AgentsEvent], None] | None = None) -> None:
        self.events: list[AgentsEvent] = []
        self.failures: list[Exception] = []
        self.capture = RunCapture(sink or self.events.append, self.failures.append)
        self.error: BaseException | None = None
        self.output: Any = None

    def open_steps(self) -> tuple[AgentsEvent, ...]:
        """Return the start records without an end."""
        ended = {event.source_id for event in self.events if event.phase is not Phase.STARTED}
        return tuple(e for e in self.events if e.source_id not in ended)

    async def run(self, agent: Any, *, hooks: Any = None, stream: bool = False, **kwargs: Any):
        kwargs["hooks"] = self.capture.hooks(hooks)
        try:
            with self.capture.attached():
                if stream:
                    result = Runner.run_streamed(agent, "hi", **kwargs)
                    async for _ in result.stream_events():
                        pass
                else:
                    result = await Runner.run(agent, "hi", **kwargs)
            self.output = result.final_output
        except (Exception, asyncio.CancelledError) as error:
            self.error = error
        finally:
            self.capture.detach()
        for event in self.events:
            normalize_agents_event(event, run_id=UUID(int=1))
        return self

    def shape(self) -> list[str]:
        return [f"{e.kind} {e.phase}" for e in self.events]

    def of(self, kind: StepKind, phase: Phase | None = None) -> list[AgentsEvent]:
        return [e for e in self.events if e.kind is kind and phase in (None, e.phase)]

    def one(self, kind: StepKind, phase: Phase) -> AgentsEvent:
        (event,) = self.of(kind, phase)
        return event


def observe(agent: Any, **kwargs: Any) -> Observed:
    observed = asyncio.run(Observed().run(agent, **kwargs))
    assert observed.failures == []
    return observed


def make_agent(name: str, *steps: Any, **kwargs: Any) -> Any:
    return Agent(name=name, model=ScriptedModel(steps, emit_traces=True), **kwargs)


def say(text: str = "done") -> list[Any]:
    return [assistant_message(text)]


def call(name: str, arguments: Any = "{}", call_id: str = "c1") -> Any:
    return function_call(name, arguments, call_id=call_id)


@function_tool
def add(x: int) -> str:
    return f"sum {x}"


@function_tool
def broken() -> str:
    raise ValueError("tool failed")


@function_tool(failure_error_function=None)
def fatal() -> str:
    raise ValueError("tool failed")


@pytest.mark.parametrize("stream", [False, True])
def test_simple_run(stream: bool) -> None:
    step = ModelStep(output=say(), usage=_usage())
    observed = observe(make_agent("a", step, instructions="be brief"), stream=stream)

    assert observed.output == "done"
    assert observed.shape() == ["agent started", "llm started", "llm completed", "agent completed"]
    start, llm_start, llm_end, end = observed.events
    assert start.source_id == start.span_id == end.source_id
    assert start.parent_source_id is None
    assert start.name == "a"
    assert start.trace_id == llm_start.trace_id
    assert llm_start.mechanism is Mechanism.HOOK
    assert llm_start.source_id == llm_end.source_id
    assert llm_start.parent_source_id == start.source_id
    assert llm_start.agent == "a"
    assert llm_start.input["instructions"] == "be brief"
    assert llm_end.output[0].content[0].text == "done"
    assert llm_end.usage["total_tokens"] == 5
    assert end.output == "done"
    assert end.output_type == "str"
    assert all(e.timestamp.tzinfo for e in observed.events)
    assert observed.open_steps() == ()
    assert observed.capture.final_output_seen


def _usage() -> Usage:
    return Usage(requests=1, input_tokens=3, output_tokens=2, total_tokens=5)


class NamedModel(ScriptedModel):
    """Emits a generation span with a model name, as the SDK's own models do."""

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        with generation_span(model="gpt-test"):
            return await super().get_response(*args, **kwargs)


def test_model_name_comes_from_the_suppressed_span() -> None:
    observed = observe(Agent(name="a", model=NamedModel([say()])))

    llm = observed.one(StepKind.LLM, Phase.COMPLETED)
    assert (llm.name, llm.model) == ("gpt-test", "gpt-test")
    assert len(observed.of(StepKind.LLM)) == 2


def test_successful_tool() -> None:
    observed = observe(make_agent("a", [call("add", '{"x":2}')], say(), tools=[add]))

    start, end = observed.of(StepKind.TOOL)
    assert start.parent_source_id == observed.events[0].source_id
    assert start.input is MISSING
    assert (end.phase, end.name, end.agent) == (Phase.COMPLETED, "add", "a")
    assert (end.input, end.output, end.tool_call_id) == ('{"x":2}', "sum 2", "c1")
    assert end.handled is False
    assert observed.one(StepKind.AGENT, Phase.COMPLETED).tools == ["add"]


def test_tool_content_does_not_depend_on_sdk_sensitive_data_setting() -> None:
    config = RunConfig(trace_include_sensitive_data=False)
    observed = observe(
        make_agent("a", [call("add", '{"x":2}')], say(), tools=[add]), run_config=config
    )
    end = observed.one(StepKind.TOOL, Phase.COMPLETED)
    assert (end.input, end.output) == ('{"x":2}', "sum 2")


def test_handled_tool_error() -> None:
    observed = observe(make_agent("a", [call("broken")], say(), tools=[broken]))

    assert observed.error is None
    end = observed.one(StepKind.TOOL, Phase.FAILED)
    assert end.handled is True
    assert end.error is not None
    assert "An error occurred" in end.output


@pytest.mark.parametrize("stream", [False, True])
def test_raised_tool_error(stream: bool) -> None:
    observed = observe(make_agent("a", [call("fatal")], tools=[fatal]), stream=stream)

    assert isinstance(observed.error, UserError)
    end = observed.one(StepKind.TOOL, Phase.FAILED)
    assert end.handled is False
    assert "tool failed" in (end.error.message or "")
    assert observed.one(StepKind.AGENT, Phase.FAILED)
    assert observed.of(StepKind.LLM, Phase.FAILED) == []
    assert not observed.capture.final_output_seen


@pytest.mark.parametrize("config", [None, NO_TRACING])
def test_parallel_calls_of_the_same_tool(config: Any) -> None:
    @function_tool
    async def wait(ticks: int) -> str:
        for _ in range(ticks):
            await asyncio.sleep(0)
        return str(ticks)

    calls = [call("wait", f'{{"ticks":{n}}}', f"c{n}") for n in (9, 5, 1)]
    observed = observe(make_agent("a", calls, say(), tools=[wait]), run_config=config)

    started = observed.of(StepKind.TOOL, Phase.STARTED)
    ended = observed.of(StepKind.TOOL, Phase.COMPLETED)
    assert {e.tool_call_id: e.output for e in ended} == {"c9": "9", "c5": "5", "c1": "1"}
    assert {e.source_id for e in started} == {e.source_id for e in ended}
    assert len({e.source_id for e in ended}) == 3
    assert observed.open_steps() == ()


def test_handoff() -> None:
    target = make_agent("b", say("from b"))
    observed = observe(make_agent("a", [call("transfer_to_b")], handoffs=[target]))

    first, second = observed.of(StepKind.AGENT, Phase.STARTED)
    start, end = observed.of(StepKind.HANDOFF)
    assert start.parent_source_id == first.source_id
    assert end.phase is Phase.COMPLETED
    assert (end.from_agent, end.to_agent, end.name) == ("a", "b", "b")
    assert (first.name, second.name) == ("a", "b")
    assert observed.of(StepKind.AGENT, Phase.COMPLETED)[0].handoffs == ["b"]


@pytest.mark.parametrize("stream", [False, True])
def test_nested_agent_tool(stream: bool) -> None:
    inner = make_agent("inner", [call("add", '{"x":1}', "n1")], say("in"), tools=[add])
    tools = [inner.as_tool("ask", "Ask the inner agent")]
    observed = observe(
        make_agent("outer", [call("ask", '{"input":"q"}')], say(), tools=tools), stream=stream
    )

    started = {e.name: e for e in observed.events if e.phase is Phase.STARTED and e.name}
    assert started["ask"].parent_source_id == started["outer"].source_id
    assert started["inner"].parent_source_id == started["ask"].source_id
    assert started["add"].parent_source_id == started["inner"].source_id
    assert started["add"].agent == "inner"
    nested = [e for e in observed.of(StepKind.LLM, Phase.STARTED) if e.mechanism is Mechanism.SPAN]
    assert [e.parent_source_id for e in nested] == [started["inner"].source_id] * 2
    assert len(observed.of(StepKind.LLM, Phase.STARTED)) == 4
    assert observed.open_steps() == ()


def test_custom_spans_attach_to_the_nearest_step() -> None:
    @function_tool
    def work() -> str:
        with custom_span("load", {"rows": 1}):
            return "ok"

    observed = observe(make_agent("a", [call("work")], say(), tools=[work]))
    start, end = observed.of(StepKind.CUSTOM)
    assert start.parent_source_id == observed.one(StepKind.TOOL, Phase.STARTED).source_id
    assert (end.name, end.output) == ("load", {"rows": 1})


def test_input_guardrail_trip() -> None:
    @input_guardrail
    async def block(*_: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    observed = observe(make_agent("a", say(), input_guardrails=[block]))
    assert isinstance(observed.error, InputGuardrailTripwireTriggered)
    end = observed.one(StepKind.GUARDRAIL, Phase.COMPLETED)
    assert (end.name, end.triggered) == ("block", True)
    # Whether the parallel model call started is up to the event loop.
    assert observed.of(StepKind.LLM, Phase.FAILED) == []


def test_output_guardrail_trip() -> None:
    @output_guardrail
    async def check(*_: Any) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    observed = observe(make_agent("a", say(), output_guardrails=[check]))
    assert isinstance(observed.error, OutputGuardrailTripwireTriggered)
    assert observed.one(StepKind.GUARDRAIL, Phase.COMPLETED).triggered is True
    assert observed.one(StepKind.AGENT, Phase.FAILED).output == "done"
    assert observed.capture.final_output_seen


@pytest.mark.parametrize("stream", [False, True])
def test_model_failure(stream: bool) -> None:
    observed = observe(make_agent("a", RuntimeError("model down")), stream=stream)

    assert isinstance(observed.error, RuntimeError)
    assert observed.shape() == ["agent started", "llm started", "llm failed", "agent failed"]
    failed = observed.one(StepKind.LLM, Phase.FAILED)
    assert failed.source_id == observed.one(StepKind.LLM, Phase.STARTED).source_id
    assert failed.error.type == "RuntimeError"
    assert "model down" in failed.error.message
    assert failed.input is MISSING
    assert observed.open_steps() == ()


def test_model_failure_without_task_and_turn_spans() -> None:
    config = RunConfig(tracing={"include_task_and_turn_spans": False})
    observed = observe(make_agent("a", RuntimeError("model down")), run_config=config)
    assert observed.shape() == ["agent started", "llm started", "llm failed", "agent failed"]


def retrying(delay: float = 0) -> ModelSettings:
    return ModelSettings(
        retry=ModelRetrySettings(
            max_retries=1, policy=lambda _: True, backoff={"initial_delay": delay, "jitter": False}
        )
    )


def test_retried_model_call_is_one_completed_call() -> None:
    agent = make_agent("a", RuntimeError("flaky"), say(), model_settings=retrying())
    observed = observe(agent)

    assert len(agent.model.calls) == 2
    assert observed.shape() == ["agent started", "llm started", "llm completed", "agent completed"]


def test_exhausted_retries_are_one_failed_call() -> None:
    agent = make_agent(
        "a", RuntimeError("first"), RuntimeError("second"), model_settings=retrying()
    )
    observed = observe(agent)
    assert "second" in observed.one(StepKind.LLM, Phase.FAILED).error.message


async def _cancel_when(observed: Observed, agent: Any, ready: Callable[[], bool]) -> None:
    task = asyncio.create_task(observed.run(agent))
    async with asyncio.timeout(10):
        while not ready():
            await asyncio.sleep(0.001)
    task.cancel()
    await task


def test_cancelled_model_call_remains_open() -> None:
    started: list[bool] = []

    async def hang(_: Any) -> Any:
        started.append(True)
        await asyncio.sleep(60)

    observed = Observed()
    asyncio.run(
        _cancel_when(observed, make_agent("a", ModelStep.respond(hang)), lambda: bool(started))
    )
    assert isinstance(observed.error, asyncio.CancelledError)
    assert observed.of(StepKind.LLM, Phase.FAILED) == []
    (step,) = observed.open_steps()
    assert step.kind is StepKind.LLM
    assert step.source_id == observed.one(StepKind.LLM, Phase.STARTED).source_id


def test_model_call_cancelled_between_retries_remains_open() -> None:
    agent = make_agent("a", RuntimeError("flaky"), say(), model_settings=retrying(delay=60))

    def ready() -> bool:
        call = observed.capture._call
        return call is not None and call.error is not None

    observed = Observed()
    asyncio.run(_cancel_when(observed, agent, ready))
    assert observed.of(StepKind.LLM, Phase.FAILED) == []
    assert [step.kind for step in observed.open_steps()] == [StepKind.LLM]


def test_tracing_disabled_records_hook_steps() -> None:
    target = make_agent("b", say("from b"))
    agent = make_agent(
        "a",
        [call("add", '{"x":2}')],
        [call("transfer_to_b", call_id="c2")],
        tools=[add],
        handoffs=[target],
    )
    observed = observe(agent, run_config=NO_TRACING)

    assert {e.mechanism for e in observed.events} == {Mechanism.HOOK}
    assert {e.span_id for e in observed.events} == {None}
    first, second = observed.of(StepKind.AGENT, Phase.STARTED)
    tool = observed.one(StepKind.TOOL, Phase.COMPLETED)
    assert (tool.output, tool.parent_source_id) == ("sum 2", first.source_id)
    handoff = observed.one(StepKind.HANDOFF, Phase.COMPLETED)
    assert (handoff.from_agent, handoff.to_agent) == ("a", "b")
    assert handoff.parent_source_id == first.source_id
    assert observed.of(StepKind.LLM, Phase.STARTED)[-1].parent_source_id == second.source_id
    ended = observed.of(StepKind.AGENT, Phase.COMPLETED)
    assert [e.output for e in ended] == [MISSING, "from b"]
    assert observed.open_steps() == ()


def test_tracing_disabled_leaves_failed_steps_open() -> None:
    observed = observe(make_agent("a", [call("fatal")], tools=[fatal]), run_config=NO_TRACING)
    assert [step.kind for step in observed.open_steps()] == [
        StepKind.AGENT,
        StepKind.TOOL,
    ]


def test_concurrent_runs_in_one_trace_are_separate() -> None:
    async def main() -> list[Observed]:
        with trace("outer"):
            return await asyncio.gather(
                *(
                    Observed().run(
                        make_agent(name, [call("add", '{"x":1}')], say(name), tools=[add])
                    )
                    for name in ("a", "b")
                )
            )

    first, second = asyncio.run(main())
    assert first.shape() == second.shape()
    assert {e.agent or e.name for e in first.events} == {"a"}
    assert {e.agent or e.name for e in second.events} == {"b"}
    assert {e.trace_id for e in first.events} == {e.trace_id for e in second.events}
    assert first.failures == second.failures == []


def test_nested_captures_both_record() -> None:
    inner = Observed()

    @function_tool
    async def ask() -> str:
        return (await inner.run(make_agent("inner", say("in")))).output

    outer = observe(make_agent("outer", [call("ask")], say(), tools=[ask]))

    assert inner.shape() == ["agent started", "llm started", "llm completed", "agent completed"]
    assert inner.events[0].parent_source_id is None
    names = [e.name for e in outer.of(StepKind.AGENT, Phase.STARTED)]
    assert names == ["outer", "inner"]
    assert outer.of(StepKind.AGENT, Phase.STARTED)[1].source_id == inner.events[0].source_id
    assert inner.failures == []


class RecordingHooks(RunHooks):
    def __init__(self, events: list[AgentsEvent], fail: str | None = None) -> None:
        self.events = events
        self.fail = fail
        self.calls: list[tuple[str, int]] = []

    def _note(self, name: str) -> None:
        self.calls.append((name, len(self.events)))
        if name == self.fail:
            raise LookupError(name)

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        self._note("agent_start")

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        self._note("agent_end")

    async def on_llm_start(self, context: Any, agent: Any, prompt: Any, items: Any) -> None:
        self._note("llm_start")

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        self._note("llm_end")

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        self._note("tool_start")

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        self._note("tool_end")

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        self._note(f"handoff {from_agent.name} {to_agent.name}")


async def _run_with_hooks(fail: str | None = None) -> tuple[Observed, RecordingHooks]:
    observed = Observed()
    hooks = RecordingHooks(observed.events, fail)
    target = make_agent("b", say())
    agent = make_agent(
        "a",
        [call("add", '{"x":1}')],
        [call("transfer_to_b", call_id="c2")],
        tools=[add],
        handoffs=[target],
    )
    return await observed.run(agent, hooks=hooks, run_config=NO_TRACING), hooks


def test_user_hooks_run_before_starts_and_after_ends() -> None:
    observed, hooks = asyncio.run(_run_with_hooks())
    assert observed.error is None
    assert hooks.calls == [
        ("agent_start", 0),
        ("llm_start", 1),
        ("llm_end", 3),
        ("tool_start", 3),
        ("tool_end", 5),
        ("llm_start", 5),
        ("llm_end", 7),
        ("handoff a b", 9),
        ("agent_start", 9),
        ("llm_start", 10),
        ("llm_end", 12),
        ("agent_end", 13),
    ]


@pytest.mark.parametrize("name", ["agent_start", "llm_start", "llm_end", "agent_end"])
def test_user_hook_exceptions_propagate(name: str) -> None:
    observed, _ = asyncio.run(_run_with_hooks(name))
    assert isinstance(observed.error, LookupError)
    assert observed.failures == []


def test_raising_tool_end_hook_is_not_a_handled_tool_error() -> None:
    observed = Observed()
    agent = make_agent("a", [call("add", '{"x":1}')], say(), tools=[add])
    asyncio.run(observed.run(agent, hooks=RecordingHooks(observed.events, "tool_end")))

    assert isinstance(observed.error, UserError)
    failed = observed.one(StepKind.TOOL, Phase.FAILED)
    assert failed.handled is False
    assert failed.output == "sum 1"


def test_invalid_user_hooks_are_rejected_by_the_sdk() -> None:
    observed = observe(make_agent("a", say()), hooks=AgentHooks())
    assert isinstance(observed.error, TypeError)
    assert observed.events == []


@pytest.mark.parametrize("config", [None, NO_TRACING])
def test_failing_sink_does_not_affect_the_run(config: Any) -> None:
    def sink(_: AgentsEvent) -> None:
        raise OSError("disk full")

    observed = Observed(sink)
    asyncio.run(
        observed.run(
            make_agent("a", [call("add", '{"x":1}')], say(), tools=[add]), run_config=config
        )
    )
    assert observed.output == "done"
    assert len(observed.failures) == 8
    assert observed.open_steps() == ()


def test_failing_failure_handler_does_not_affect_the_run() -> None:
    def fail(_: Any) -> None:
        raise OSError("disk full")

    async def main() -> Any:
        capture = RunCapture(fail, fail)
        with capture.attached():
            result = await Runner.run(make_agent("a", say()), "hi", hooks=capture.hooks())
        capture.detach()
        return result.final_output

    assert asyncio.run(main()) == "done"


def test_detach_and_lost_processor() -> None:
    capture = RunCapture(lambda _: None, lambda _: None)
    assert not capture.processor_lost()
    with capture.attached():
        assert len(get_trace_processors()) == 1
        assert not capture.processor_lost()
        set_trace_processors([])
        assert capture.processor_lost()
    capture.detach()
    capture.detach()
    assert not capture.processor_lost()
    assert get_trace_processors() == ()


def test_provider_without_inspection(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported(*_: Any) -> Any:
        raise NotImplementedError

    module = "agentguard.integrations.openai_agents.capture"
    monkeypatch.setattr(f"{module}.get_trace_processors", unsupported)
    monkeypatch.setattr(f"{module}.remove_trace_processor", unsupported)
    observed = Observed()
    with observed.capture.attached():
        assert not observed.capture.processor_lost()
        observed.capture.detach()
        with trace("t"), custom_span("late"):
            pass
    assert observed.events == observed.failures == []


def test_work_outside_the_context_is_not_recorded() -> None:
    observed = Observed()
    with observed.capture.attached():
        pass
    with trace("t"), custom_span("other"):
        pass
    observed.capture.detach()
    assert observed.events == []


def test_work_outliving_its_parent_keeps_the_parent() -> None:
    release: list[Awaitable[None]] = []

    async def main() -> Observed:
        done = asyncio.Event()

        async def later() -> None:
            await done.wait()
            with custom_span("late"):
                pass

        @function_tool
        async def spawn() -> str:
            release.append(asyncio.create_task(later()))
            return "ok"

        observed = Observed()
        agent = make_agent("a", [call("spawn")], say(), tools=[spawn])
        with observed.capture.attached():
            await Runner.run(agent, "hi", hooks=observed.capture.hooks())
        done.set()
        await release[0]
        observed.capture.detach()
        return observed

    observed = asyncio.run(main())
    tool = observed.one(StepKind.TOOL, Phase.STARTED)
    assert observed.one(StepKind.CUSTOM, Phase.STARTED).parent_source_id == tool.source_id


def test_memory_for_ended_spans_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture_module, "_MAX_ENDED_SPANS", 3)

    @function_tool
    def many() -> str:
        for number in range(10):
            with custom_span(f"span {number}"):
                pass
        return "ok"

    observed = observe(make_agent("a", [call("many", "{}")], say(), tools=[many]))
    assert len(observed.of(StepKind.CUSTOM, Phase.COMPLETED)) == 10
    assert len(observed.capture._ended) == 3
    assert observed.capture._nodes == {}


def test_screenshot_of_a_computer_tool_is_not_stored() -> None:
    screenshot = "aGVsbG8gc2NyZWVu"
    observed = Observed()
    hooks, agent = observed.capture.hooks(), make_agent("a", say())
    tool = ComputerTool(computer=lambda **_: None)

    async def use() -> None:
        await hooks.on_tool_start(None, agent, tool)
        await hooks.on_tool_end(None, agent, tool, screenshot)

    asyncio.run(use())
    assert observed.failures == []
    end = observed.one(StepKind.TOOL, Phase.COMPLETED)
    stored = normalize_agents_event(end, run_id=uuid4())
    assert stored.payload["output"]["__omitted__"] == "binary"
    assert screenshot not in stored.model_dump_json()
