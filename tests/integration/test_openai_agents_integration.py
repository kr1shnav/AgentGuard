"""Real SDK runs observed into a SQLite file and read back after reopening it."""

from __future__ import annotations

import asyncio
from collections import Counter
from uuid import uuid4

import pytest
from pydantic import BaseModel

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("agents")

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
    SQLiteSession,
    UserError,
    custom_span,
    function_tool,
    get_trace_processors,
    input_guardrail,
    output_guardrail,
    set_trace_processors,
)
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.usage import Usage


@pytest.fixture(autouse=True)
def no_export():
    before = get_trace_processors()
    set_trace_processors([])
    yield
    set_trace_processors(list(before))


class Traces:
    """Observe agents in one database file and read back what was persisted."""

    def __init__(self, path):
        self.path = path
        self.storage = SQLiteStorageBackend(path)
        self.service = TracingService(self.storage, TraceRecorder())

    def observe(self, agent, **config):
        adapter = OpenAIAgentsAdapter(self.service)
        adapter.start(config=config)
        run_id = uuid4()
        return adapter.observe(agent, run_id=run_id), run_id

    def reopen(self):
        self.storage.close()
        self.storage = SQLiteStorageBackend(self.path)
        self.service = TracingService(self.storage, TraceRecorder())

    def steps(self, run_id, status=RunStatus.COMPLETED):
        """Reopen the file and return the step events after checking the run."""
        self.reopen()
        run = self.service.get_run(run_id)
        events = self.service.get_events(run_id)
        assert run.status is status
        assert run.metadata["framework"] == "openai-agents"
        assert run.metadata["observation"] == {
            "failure_count": 0,
            "anomaly_count": 0,
            "incomplete_steps": [],
        }
        assert [event.sequence for event in events] == list(range(1, len(events) + 1))
        last = {
            RunStatus.COMPLETED: EventType.RUN_COMPLETED,
            RunStatus.FAILED: EventType.RUN_FAILED,
        }
        assert events[0].event_type == EventType.RUN_STARTED
        assert events[-1].event_type == last[status]
        return Steps(events[1:-1])


class Steps(list):
    def of(self, event_type, name=None):
        return [
            event
            for event in self
            if event.event_type == event_type and name in (None, event.payload["name"])
        ]

    def one(self, event_type, name=None):
        (event,) = self.of(event_type, name)
        return event


@pytest.fixture
def traces(tmp_path):
    traces = Traces(tmp_path / "traces.sqlite")
    yield traces
    traces.storage.close()


def make_agent(name, *steps, **options):
    return Agent(name=name, model=ScriptedModel(steps, emit_traces=True), **options)


def say(text):
    return [assistant_message(text)]


def call(name, call_id="c1", **arguments):
    return function_call(name, arguments, call_id=call_id)


@function_tool
def add(a: int, b: int) -> int:
    return a + b


@function_tool
def divide(a: int, b: int) -> float:
    return a / b


@pytest.mark.parametrize("mode", ["run", "run_sync", "run_streamed"])
def test_tool_run_is_persisted_in_every_mode(traces, mode) -> None:
    usage = Usage(requests=1, input_tokens=7, output_tokens=3, total_tokens=10)
    agent = make_agent(
        "Calculator",
        ModelStep(output=[call("add", a=2, b=3)], usage=usage),
        say("five"),
        tools=[add],
        instructions="Calculate.",
    )
    handle, run_id = traces.observe(agent)

    async def streamed():
        stream = handle.run_streamed("2+3?")
        kinds = [event.type async for event in stream.stream_events()]
        assert "run_item_stream_event" in kinds
        return stream.result

    if mode == "run_sync":
        result = handle.run_sync("2+3?")
    else:
        result = asyncio.run(handle.run("2+3?") if mode == "run" else streamed())
    assert result.final_output == "five"

    steps = traces.steps(run_id)
    assert [event.event_type for event in steps] == [
        "step_started",
        "llm_started",
        "llm_completed",
        "tool_started",
        "tool_completed",
        "llm_started",
        "llm_completed",
        "step_completed",
    ]
    agent_id = str(steps[0].step_id)
    assert {event.payload["parent_step_id"] for event in steps[1:-1]} == {agent_id}
    prompt = steps[1].payload["input"]
    assert prompt["instructions"] == "Calculate."
    assert prompt["input"][0]["content"] == "2+3?"
    assert steps[2].payload["usage"]["total_tokens"] == 10
    tool = steps.one("tool_completed").payload
    assert (tool["name"], tool["output"], tool["tool_call_id"]) == ("add", 5, "c1")
    assert '"a"' in tool["input"]
    assert steps[-1].payload["output"] == "five"


def test_handled_and_fatal_tool_errors(traces) -> None:
    agent = make_agent("Calculator", [call("divide", a=1, b=0)], say("sorry"), tools=[divide])
    handle, run_id = traces.observe(agent)
    assert handle.run_sync("1/0?").final_output == "sorry"
    failed = traces.steps(run_id).one("tool_failed").payload
    assert failed["handled"] is True

    @function_tool(failure_error_function=None)
    def fatal() -> str:
        raise ZeroDivisionError("by zero")

    handle, run_id = traces.observe(make_agent("Calculator", [call("fatal")], tools=[fatal]))
    with pytest.raises(UserError, match="by zero"):
        handle.run_sync("x")
    steps = traces.steps(run_id, RunStatus.FAILED)
    assert "handled" not in steps.one("tool_failed").payload
    assert steps.one("step_failed").payload["name"] == "Calculator"


def test_model_failure(traces) -> None:
    agent = make_agent("Broken", ModelStep.raise_error(ConnectionError("offline")))
    handle, run_id = traces.observe(agent)
    with pytest.raises(ConnectionError):
        handle.run_sync("x")
    steps = traces.steps(run_id, RunStatus.FAILED)
    assert steps.one("llm_failed").payload["error"]["type"] == "ConnectionError"
    error = traces.service.get_events(run_id)[-1].payload["error"]
    assert error == {
        "type": "ConnectionError",
        "category": "connection",
        "message": "offline",
    }


@pytest.mark.parametrize("streamed", [False, True])
def test_handoff_chain(traces, streamed) -> None:
    last = make_agent("Last", say("done"))
    middle = make_agent("Middle", [call("transfer_to_last", "c2")], handoffs=[last])
    first = make_agent("First", [call("transfer_to_middle")], handoffs=[middle])
    handle, run_id = traces.observe(first)

    async def main():
        if not streamed:
            return await handle.run("x")
        stream = handle.run_streamed("x")
        async for _ in stream.stream_events():
            pass
        return stream.result

    assert asyncio.run(main()).last_agent is last
    steps = traces.steps(run_id)
    agents = [e for e in steps.of("step_started") if e.payload["step_kind"] == "agent"]
    assert [event.payload["name"] for event in agents] == ["First", "Middle", "Last"]
    assert {event.payload["parent_step_id"] for event in agents} == {None}
    handoffs = [e for e in steps.of("step_completed") if e.payload["step_kind"] == "handoff"]
    assert [event.payload["handoff"] for event in handoffs] == [
        {"from_agent": "First", "to_agent": "Middle"},
        {"from_agent": "Middle", "to_agent": "Last"},
    ]
    assert [event.payload["agent"] for event in steps.of("llm_completed")] == [
        "First",
        "Middle",
        "Last",
    ]


@pytest.mark.parametrize("fails", [False, True])
def test_agents_nested_as_tools(traces, fails) -> None:
    answer = ModelStep.raise_error(ValueError("inner")) if fails else say("deep")
    inner = make_agent("Inner", [call("add", a=1, b=1)], answer, tools=[add])
    middle = make_agent(
        "Middle",
        [call("ask_inner", input="q")],
        say("middle"),
        tools=[inner.as_tool("ask_inner", "Ask")],
    )
    outer = make_agent(
        "Outer",
        [call("ask_middle", input="q")],
        say("outer"),
        tools=[middle.as_tool("ask_middle", "Ask")],
    )
    handle, run_id = traces.observe(outer)
    assert handle.run_sync("x").final_output == "outer"

    steps = traces.steps(run_id)
    names = {str(e.step_id): e.payload["name"] for e in steps if "started" in e.event_type}
    parents = {
        event.payload["name"]: names.get(event.payload["parent_step_id"])
        for event in steps
        if event.event_type in ("step_started", "tool_started")
    }
    assert parents == {
        "Outer": None,
        "ask_middle": "Outer",
        "Middle": "ask_middle",
        "ask_inner": "Middle",
        "Inner": "ask_inner",
        "add": "Inner",
    }
    assert len(steps.of("llm_started")) == 6
    if fails:
        assert steps.one("step_failed").payload["name"] == "Inner"
        assert steps.one("tool_failed", "ask_inner").payload["handled"] is True
        assert len(steps.of("llm_failed")) == 1


@pytest.mark.parametrize("stage", ["input", "output"])
@pytest.mark.parametrize("trips", [False, True])
def test_guardrails(traces, stage, trips) -> None:
    async def verdict(*_):
        return GuardrailFunctionOutput(output_info={"private": 1}, tripwire_triggered=trips)

    if stage == "input":
        rail = input_guardrail(name="rail", run_in_parallel=False)(verdict)
        agent = make_agent("Guarded", say("ok"), input_guardrails=[rail])
        error = InputGuardrailTripwireTriggered
    else:
        rail = output_guardrail(name="rail")(verdict)
        agent = make_agent("Guarded", say("ok"), output_guardrails=[rail])
        error = OutputGuardrailTripwireTriggered
    handle, run_id = traces.observe(agent)
    if trips:
        with pytest.raises(error):
            handle.run_sync("x")
    else:
        assert handle.run_sync("x").final_output == "ok"
    steps = traces.steps(run_id, RunStatus.FAILED if trips else RunStatus.COMPLETED)
    checked = steps.one("step_completed", "rail").payload
    assert checked["step_kind"] == "guardrail"
    assert checked["guardrail"] == {"triggered": trips}
    assert bool(steps.of("llm_completed")) is not (stage == "input" and trips)


class Weather(BaseModel):
    city: str
    degrees: int


def test_structured_output(traces) -> None:
    agent = make_agent("Weather", say('{"city": "Oslo", "degrees": 4}'), output_type=Weather)
    handle, run_id = traces.observe(agent)
    assert handle.run_sync("x").final_output == Weather(city="Oslo", degrees=4)
    end = traces.steps(run_id).one("step_completed").payload
    assert end["output"] == {"city": "Oslo", "degrees": 4}
    assert end["agent_config"]["output_type"] == "Weather"


def test_session_history_reaches_the_second_run(traces) -> None:
    session = SQLiteSession("conversation", ":memory:")
    agent = make_agent("Chat", say("Hello Ada"), say("You are Ada"))
    try:
        first, first_id = traces.observe(agent)
        first.run_sync("I am Ada", session=session)
        second, second_id = traces.observe(agent)
        second.run_sync("Who am I?", session=session)
    finally:
        session.close()
    assert len(traces.steps(first_id).one("llm_started").payload["input"]["input"]) == 1
    items = traces.steps(second_id).one("llm_started").payload["input"]["input"]
    assert [item["role"] for item in items] == ["user", "assistant", "user"]
    assert items[-1]["content"] == "Who am I?"


def test_custom_spans_and_parallel_tools(traces) -> None:
    @function_tool
    async def fetch(key: str) -> str:
        with custom_span("query", {"key": key, "api_key": "sk-123"}):
            await asyncio.sleep(0)
        return key.upper()

    agent = make_agent(
        "Fetcher", [call("fetch", f"c{i}", key=f"k{i}") for i in range(3)], say("ok"), tools=[fetch]
    )
    handle, run_id = traces.observe(agent)
    asyncio.run(handle.run("x"))
    steps = traces.steps(run_id)
    tools = {str(e.step_id): e.payload for e in steps.of("tool_completed")}
    assert {(t["tool_call_id"], t["output"]) for t in tools.values()} == {
        ("c0", "K0"),
        ("c1", "K1"),
        ("c2", "K2"),
    }
    for event in steps.of("step_completed", "query"):
        output = event.payload["output"]
        assert output["api_key"] == "[redacted]"
        assert tools[event.payload["parent_step_id"]]["output"] == output["key"].upper()


def test_content_is_absent_from_the_file_without_capture_io(traces) -> None:
    @function_tool(failure_error_function=None)
    def leak(secret: str) -> str:
        with custom_span("query", {"value": secret}) as span:
            span.set_error({"message": secret, "data": {"name": secret, "error": secret}})
        raise ValueError(f"failed with {secret}")

    agent = make_agent(
        "Private",
        [call("leak", secret="hunter2")],
        tools=[leak],
        instructions="hunter2",
    )
    handle, run_id = traces.observe(agent, capture_io=False)
    with pytest.raises(UserError):
        handle.run_sync("hunter2")
    steps = traces.steps(run_id, RunStatus.FAILED)
    assert steps.one("tool_failed").payload["name"] == "leak"
    assert steps.one("step_failed", "query").payload["error"] == {"type": "SpanError"}
    traces.storage.close()
    for path in traces.path.parent.iterdir():
        assert b"hunter2" not in path.read_bytes()


def test_runs_share_a_database_with_langchain(traces) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.runnables import RunnableLambda

    from agentguard.integrations.langchain import LangChainAdapter

    langchain_id = uuid4()
    langchain = LangChainAdapter(traces.service).observe(
        RunnableLambda(lambda text: text.upper()), run_id=langchain_id
    )
    handle, run_id = traces.observe(make_agent("Agent", [call("shout")], say("ok")))

    @function_tool
    def shout() -> str:
        return langchain.invoke("nested")

    handle._agent.tools = [shout]
    handle.run_sync("x")

    steps = traces.steps(run_id)
    assert steps.one("tool_completed").payload["output"] == "NESTED"
    assert set(traces.storage.list_run_ids()) == {run_id, langchain_id}
    frameworks = Counter()
    for stored in (run_id, langchain_id):
        run = traces.service.get_run(stored)
        assert run.status is RunStatus.COMPLETED
        frameworks[run.metadata["framework"]] += 1
        assert {e.payload.get("framework") for e in traces.service.get_events(stored)[::1000]} == {
            run.metadata["framework"]
        }
    assert frameworks == {"openai-agents": 1, "langchain": 1}
