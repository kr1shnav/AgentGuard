"""The same executions observed in each framework, read back as traces from a SQLite file."""

from __future__ import annotations

import asyncio
import io
import operator
import threading
from collections import Counter
from functools import partial
from typing import Annotated
from uuid import UUID, uuid4

import pytest

from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.integrations.openai_agents import OpenAIAgentsAdapter
from agentguard.observability import (
    DurationSource,
    ExportFormat,
    RunTrace,
    SpanKind,
    SpanStatus,
    compute_metrics,
    diagnose,
    load_trace,
    read_trace,
    write_trace,
)
from agentguard.storage import RunQuery, SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("langgraph")
pytest.importorskip("agents")

from agents import (
    Agent,
    default_tool_error_function,
    function_tool,
    get_current_span,
    get_trace_processors,
    set_trace_processors,
)
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.usage import Usage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt
from typing_extensions import TypedDict

SECRET = "hunter2"
USAGES = ((7, 3), (11, 5), (13, 2))
FRAMEWORKS = ("langgraph", "langchain", "openai-agents")
COMPLETE = ("langchain", "openai-agents")  # These report model and tool calls.


@pytest.fixture(autouse=True)
def no_sdk_export():
    before = get_trace_processors()
    set_trace_processors([])
    yield
    set_trace_processors(list(before))


# One script for every framework: an answer is a text, an exception, or tool calls.


def calls(*names, **arguments):
    return [(name, arguments, f"{name}-{number}") for number, name in enumerate(names)]


class ScriptedChat(BaseChatModel):
    """LangChain model which answers from a script and reports usage."""

    script: list
    model_name: str = "chat"

    @property
    def _llm_type(self):
        return "scripted"

    def _answer(self):
        inputs, outputs = USAGES[-len(self.script)]
        answer = self.script.pop(0)
        if isinstance(answer, Exception):
            raise answer
        usage = {
            "input_tokens": inputs,
            "output_tokens": outputs,
            "total_tokens": inputs + outputs,
        }
        if isinstance(answer, str):
            return AIMessage(answer, usage_metadata=usage)
        tool_calls = [{"name": name, "args": args, "id": key} for name, args, key in answer]
        return AIMessage("", tool_calls=tool_calls, usage_metadata=usage)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._answer())])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        answer = self._answer()
        for text in answer.content:
            yield ChatGenerationChunk(message=AIMessageChunk(text))
        rest = AIMessageChunk(
            "", tool_calls=answer.tool_calls, usage_metadata=answer.usage_metadata
        )
        yield ChatGenerationChunk(message=rest)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def build_graph(script, tools=(), fatal=False, **options):
    model = ScriptedChat(script=list(script))
    builder = StateGraph(State)
    builder.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
    tool_node = ToolNode(
        [StructuredTool.from_function(tool, description="A tool") for tool in tools],
        handle_tool_errors=not fatal,
    )
    builder.add_node("tools", tool_node)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    return builder.compile(**options)


def build_agent(script, tools=(), fatal=False, name="Agent", **options):
    def respond(answer, inputs, outputs, call):
        """Describe the call on its span, as the models of the SDK do, and answer."""
        span = get_current_span().span_data
        span.model = "chat"
        if isinstance(answer, Exception):
            return ModelStep.raise_error(answer)
        span.usage = {"input_tokens": inputs, "output_tokens": outputs}
        total = inputs + outputs
        usage = Usage(requests=1, input_tokens=inputs, output_tokens=outputs, total_tokens=total)
        if isinstance(answer, str):
            return ModelStep(output=[assistant_message(answer)], usage=usage)
        output = [function_call(name, args, call_id=key) for name, args, key in answer]
        return ModelStep(output=output, usage=usage)

    steps = [
        ModelStep.respond(partial(respond, answer, *usage))
        for answer, usage in zip(script, USAGES[-len(script) :], strict=True)
    ]
    wrap = partial(
        function_tool,
        failure_error_function=None if fatal else default_tool_error_function,
    )
    return Agent(
        name=name,
        model=ScriptedModel(steps, emit_traces=True),
        tools=[tool if hasattr(tool, "name") else wrap(tool) for tool in tools],
        **options,
    )


def add(a: int, b: int) -> int:
    return a + b


def echo(text: str) -> str:
    return text


def fail(text: str) -> str:
    raise TimeoutError(f"no answer for {text}")


class Traces:
    """Observe scripts in one database file and read back their traces."""

    def __init__(self, path):
        self.path = path
        self.storage = SQLiteStorageBackend(path)

    def adapter(self, framework, **config):
        adapters = {
            "langgraph": LangGraphAdapter,
            "langchain": LangChainAdapter,
            "openai-agents": OpenAIAgentsAdapter,
        }
        adapter = adapters[framework](TracingService(self.storage, TraceRecorder()))
        adapter.start(config=config)
        return adapter

    def run(self, framework, script, tools=(), fatal=False, raises=None, prompt="go", **config):
        """Execute a script to its end and return the ID of the run."""
        build = build_agent if framework == "openai-agents" else build_graph
        run_id = uuid4()
        handle = self.adapter(framework, **config).observe(
            build(script, tools, fatal), run_id=run_id
        )
        execute = {
            "langgraph": lambda: handle.consume({"messages": [HumanMessage(prompt)]}),
            "langchain": lambda: handle.invoke({"messages": [HumanMessage(prompt)]}),
            "openai-agents": lambda: handle.run_sync(prompt),
        }[framework]
        if raises is None:
            execute()
        else:
            with pytest.raises(raises):
                execute()
        return run_id

    def load(self, run_id: UUID, status=RunStatus.COMPLETED) -> RunTrace:
        """Reopen the file and return the trace after checking what holds for every run."""
        self.storage.close()
        self.storage = SQLiteStorageBackend(self.path)
        trace = load_trace(self.storage, run_id)
        assert trace.run.status is status
        assert trace.run_duration.source is DurationSource.MEASURED
        assert [span for _, span in trace.walk() if trace.parent(span) is None] == [
            span for span in trace.spans if span.parent_id is None
        ]
        assert trace.issues == ()
        assert all(span.duration for span in trace.spans if span.started_at)
        for exported in self.exports(run_id):
            restored = read_trace(io.StringIO(exported))
            assert restored.events == self.storage.get_events(run_id)
            assert restored.trace() == trace
        return trace

    def exports(self, run_id, **options):
        for format in ExportFormat:
            output = io.StringIO()
            write_trace(self.storage, run_id, output, format=format, **options)
            yield output.getvalue()

    def find(self, **filters) -> set[UUID]:
        page = self.storage.query_runs(RunQuery(**filters))
        assert page.total == len(page.runs)
        return {run.id for run in page.runs}


@pytest.fixture
def traces(tmp_path):
    traces = Traces(tmp_path / "traces.sqlite")
    yield traces
    traces.storage.close()


def outline(trace, *kinds):
    """Return kind, name, and status of the spans of the given kinds, in order."""
    return [(s.kind.value, s.name, s.status.value) for s in trace.spans if s.kind in kinds]


def operations(trace):
    return [(kind, status) for kind, _, status in outline(trace, SpanKind.LLM, SpanKind.TOOL)]


def spent(count):
    """Return the tokens reported by the last ``count`` answers of a script."""
    inputs, outputs = zip(*USAGES[-count:], strict=True)
    return sum(inputs), sum(outputs), sum(inputs + outputs)


def tokens(trace):
    totals = compute_metrics(trace).tokens
    return totals.input_tokens, totals.output_tokens, totals.total_tokens


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_tool_run(traces, framework) -> None:
    run_id = traces.run(framework, [calls("add", a=2, b=3), "five"], [add])

    trace = traces.load(run_id)
    metrics = compute_metrics(trace)
    report = diagnose(trace)
    assert trace.framework == framework
    assert {span.framework for span in trace.spans} == {framework}
    assert report.failures == report.incomplete == ()
    if framework == "langgraph":  # Only finished nodes are known.
        assert outline(trace, *SpanKind) == [
            ("step", "model", "completed"),
            ("step", "tools", "completed"),
            ("step", "model", "completed"),
        ]
        assert metrics.tokens.calls == 0
        assert metrics.tokens.total_tokens is None
        return
    assert operations(trace) == [("llm", "completed"), ("tool", "completed"), ("llm", "completed")]
    assert tokens(trace) == spent(2)
    assert metrics.tokens.calls == metrics.tokens.calls_with_usage == 2
    assert [model.name for model in metrics.models] == ["chat"]
    (tool,) = metrics.tools
    assert (tool.name, tool.calls, tool.calls_with_duration) == ("add", 1, 1)
    measured = 2 if framework == "langchain" else 0
    assert metrics.llm.calls_with_measured_duration == measured


@pytest.mark.parametrize("framework", COMPLETE)
def test_failing_tool_whose_error_is_returned_to_the_model(traces, framework) -> None:
    trace = traces.load(traces.run(framework, [calls("fail", text="x"), "sorry"], [fail]))

    assert operations(trace) == [("llm", "completed"), ("tool", "failed"), ("llm", "completed")]
    report = diagnose(trace)
    (failure,) = report.failures
    assert (failure.name, failure.origin, failure.recovered) == ("fail", True, True)
    assert report.origins == ()
    assert report.category is None
    assert tokens(trace) == spent(2)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("operation", ["tool", "model"])
def test_failure_which_ends_the_run(traces, framework, operation) -> None:
    script = [calls("fail", text="x")]
    if operation == "model":
        script = [calls("add", a=1, b=1), ConnectionError("offline")]
    run_id = traces.run(framework, script, [add, fail], fatal=True, raises=Exception)

    trace = traces.load(run_id, RunStatus.FAILED)
    report = diagnose(trace)
    if framework == "langgraph":  # A failed node is not reported, only the run.
        assert report.failures == report.incomplete == ()
        assert report.error.message is None
    else:
        (origin,) = report.origins
        assert (origin.kind, origin.recovered) == ("llm" if operation == "model" else "tool", False)
        assert len(origin.path) > 1
        assert origin.sequence == next(
            span.last_sequence for span in trace.spans if span.id == origin.span_id
        )
        assert not any(failure.recovered for failure in report.failures)
        assert tokens(trace) == (USAGES[-len(script)] + (sum(USAGES[-len(script)]),))
    if operation == "model":
        assert (report.error.type, report.category) == ("ConnectionError", "connection")
    elif framework != "openai-agents":  # The SDK raises an error of its own.
        assert (report.error.type, report.category) == ("TimeoutError", "timeout")


@pytest.mark.parametrize("framework", COMPLETE)
def test_parallel_tools_overlap(traces, framework) -> None:
    both_running = threading.Barrier(2, timeout=20)

    def meet() -> str:
        both_running.wait()
        return "met"

    trace = traces.load(traces.run(framework, [calls("meet", "meet"), "ok"], [meet]))

    first, second = (span for span in trace.spans if span.kind is SpanKind.TOOL)
    assert first.status is second.status is SpanStatus.COMPLETED
    assert max(first.first_sequence, second.first_sequence) < min(
        first.last_sequence, second.last_sequence
    )
    assert {span.attributes["tool_call_id"] for span in (first, second)} == {"meet-0", "meet-1"}
    (tool,) = compute_metrics(trace).tools
    assert (tool.name, tool.calls) == ("meet", 2)
    assert tokens(trace) == spent(2)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_streaming_is_recorded_like_any_other_run(traces, framework) -> None:
    script = [calls("add", a=1, b=1), "two"]
    run_id = uuid4()
    prompt = {"messages": [HumanMessage("1+1?")]}
    if framework == "openai-agents":
        handle = traces.adapter(framework).observe(build_agent(script, [add]), run_id=run_id)

        async def stream():
            async for _ in handle.run_streamed("1+1?").stream_events():
                pass

        asyncio.run(stream())
    else:
        config = {"stream_mode": ["updates", "messages"]} if framework == "langgraph" else {}
        graph = build_graph(script, [add])
        handle = traces.adapter(framework, **config).observe(graph, run_id=run_id)
        if framework == "langgraph":
            handle.consume(prompt)
        else:
            chunks = [chunk.content for chunk, _ in handle.stream(prompt, stream_mode="messages")]
            assert "".join(chunks).endswith("two")

    trace = traces.load(run_id)
    if framework == "langgraph":
        assert [name for _, name, _ in outline(trace, *SpanKind)] == ["model", "tools", "model"]
        return
    assert operations(trace) == [("llm", "completed"), ("tool", "completed"), ("llm", "completed")]
    assert tokens(trace) == spent(2)
    if framework == "langchain":
        for span in trace.spans:
            if span.kind is SpanKind.LLM:
                assert 0 < span.time_to_first_token_seconds <= span.duration.seconds


def test_subgraph(traces) -> None:
    def build():
        builder = StateGraph(State)
        builder.add_node("inner", build_graph([calls("add", a=1, b=1), "two"], [add]))
        builder.add_edge(START, "inner")
        builder.add_edge("inner", END)
        return builder.compile()

    outer, full = uuid4(), uuid4()
    value = {"messages": [HumanMessage("1+1?")]}
    traces.adapter("langgraph").observe(build(), run_id=outer).consume(value)
    traces.adapter("langchain").observe(build(), run_id=full).invoke(value)

    assert outline(traces.load(outer), *SpanKind) == [("step", "inner", "completed")]
    trace = traces.load(full)
    (tool,) = (span for span in trace.spans if span.kind is SpanKind.TOOL)
    path = [span.name for span in trace.ancestors(tool)]
    assert path[0] == "tools"
    assert "inner" in path
    assert tokens(trace) == spent(2)


def test_handoff_and_agent_as_tool(traces) -> None:
    expert = build_agent(["deep"], name="Expert")
    last = build_agent(
        [calls("ask", input="q"), "done"], [expert.as_tool("ask", "Ask")], name="Last"
    )
    first = build_agent([calls("transfer_to_last")], name="First", handoffs=[last])
    run_id = uuid4()
    traces.adapter("openai-agents").observe(first, run_id=run_id).run_sync("x")

    trace = traces.load(run_id)
    agents = [span for span in trace.spans if span.kind is SpanKind.AGENT]
    assert [(span.name, trace.parent(span) and trace.parent(span).name) for span in agents] == [
        ("First", None),
        ("Last", None),
        ("Expert", "ask"),
    ]
    assert outline(trace, SpanKind.HANDOFF) == [("handoff", "Last", "completed")]
    # First, Expert, and Last, whose two answers are the last of the script.
    assert compute_metrics(trace).tokens.calls == 4
    assert tokens(trace) == tuple(map(sum, zip(spent(1), spent(1), spent(2), strict=True)))


@pytest.mark.parametrize("framework", ["langgraph", "langchain"])
def test_interrupt_is_not_a_failure(traces, framework) -> None:
    builder = StateGraph(State)
    builder.add_node("ask", lambda state: {"messages": [interrupt("ok?")]})
    builder.add_edge(START, "ask")
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    run_id = uuid4()
    if framework == "langgraph":
        handle = traces.adapter(framework, graph_config=config).observe(graph, run_id=run_id)
        handle.consume({"messages": []})
    else:
        traces.adapter(framework).observe(graph, run_id=run_id).invoke({"messages": []}, config)

    trace = traces.load(run_id)
    assert diagnose(trace).failures == ()
    interrupted = [span.name for span in trace.spans if span.status is SpanStatus.INTERRUPTED]
    assert interrupted == ([] if framework == "langgraph" else ["ask"])
    assert traces.find(has_failures=True) == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_cancelled_run(traces, framework) -> None:
    run_id = uuid4()

    async def main():
        waiting = asyncio.Event()

        async def wait() -> str:
            waiting.set()
            await asyncio.Event().wait()

        if framework == "openai-agents":
            agent = build_agent([calls("wait"), "never"], [wait])
            execution = traces.adapter(framework).observe(agent, run_id=run_id).run("x")
        else:
            model = ScriptedChat(script=[calls("wait"), "never"])

            async def ask(state):
                return {"messages": [await model.ainvoke(state["messages"])]}

            tool = StructuredTool.from_function(coroutine=wait, name="wait", description="Wait")
            builder = StateGraph(State)
            builder.add_node("model", ask)
            builder.add_node("tools", ToolNode([tool]))
            builder.add_edge(START, "model")
            builder.add_edge("model", "tools")
            handle = traces.adapter(framework).observe(builder.compile(), run_id=run_id)
            value = {"messages": [HumanMessage("x")]}
            execution = (
                handle.aconsume(value) if framework == "langgraph" else handle.ainvoke(value)
            )
        task = asyncio.create_task(execution)
        await asyncio.wait_for(waiting.wait(), 20)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())

    trace = traces.load(run_id, RunStatus.CANCELLED)
    report = diagnose(trace)
    assert report.error is report.category is None
    assert report.incomplete == ()
    assert traces.find(statuses=["cancelled"]) == {run_id}
    if framework == "langgraph":
        assert outline(trace, *SpanKind) == [("step", "model", "completed")]
        return
    # The frameworks report the cancelled operation as failed.
    assert operations(trace) == [("llm", "completed"), ("tool", "failed")]
    (origin,) = (failure for failure in report.failures if failure.origin)
    assert origin.name == "wait"
    if framework == "langchain":
        assert {failure.category for failure in report.failures} == {"cancelled"}
    assert tokens(trace) == USAGES[-2] + (sum(USAGES[-2]),)


@pytest.mark.parametrize("framework", COMPLETE)
@pytest.mark.parametrize("fatal", [False, True])
def test_without_content_capture_nothing_leaks(traces, framework, fatal) -> None:
    script = [calls("fail", text=SECRET), SECRET]
    run_id = traces.run(
        framework,
        script,
        [fail],
        fatal=fatal,
        raises=Exception if fatal else None,
        prompt=SECRET,
        capture_io=False,
    )

    trace = traces.load(run_id, RunStatus.FAILED if fatal else RunStatus.COMPLETED)
    report = diagnose(trace)
    assert report.failures
    assert all(
        failure.error is None or failure.error.message is None for failure in report.failures
    )
    texts = [trace.model_dump_json(), report.model_dump_json(), *traces.exports(run_id)]
    assert not any(SECRET in text for text in texts)
    traces.storage.close()
    for path in traces.path.parent.iterdir():
        assert SECRET.encode() not in path.read_bytes()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_captured_content_can_be_left_out_of_an_export(traces, framework) -> None:
    run_id = traces.run(framework, [calls("echo", text=SECRET), SECRET], [echo], prompt=SECRET)
    assert all(SECRET in text for text in traces.exports(run_id))
    assert not any(SECRET in text for text in traces.exports(run_id, include_content=False))


def test_queries_find_exactly_the_matching_runs(traces) -> None:
    good, handled, broken = {}, {}, {}
    for framework in FRAMEWORKS:
        good[framework] = traces.run(framework, [calls("add", a=1, b=1), "2"], [add, fail])
        handled[framework] = traces.run(framework, [calls("fail", text="x"), "no"], [add, fail])
        broken[framework] = traces.run(framework, [ConnectionError("x")], raises=ConnectionError)

    def among(runs, frameworks=FRAMEWORKS):
        return {runs[framework] for framework in frameworks}

    everything = among(good) | among(handled) | among(broken)
    assert traces.find() == everything
    for framework in FRAMEWORKS:
        expected = {good[framework], handled[framework], broken[framework]}
        assert traces.find(frameworks=[framework]) == expected
    assert traces.find(statuses=["failed"]) == among(broken)
    # The graph adapter does not see that a tool failed within a node.
    failed = among(broken) | among(handled, COMPLETE)
    assert traces.find(has_failures=True) == failed
    assert traces.find(has_failures=False) == everything - failed
    assert traces.find(tool_name="add") == among(good, COMPLETE)
    assert traces.find(tool_name="fail") == among(handled, COMPLETE)
    assert traces.find(tool_name="ad") == set()
    assert traces.find(tool_name="fail", frameworks=["langchain"]) == {handled["langchain"]}
    assert traces.find(model_name="chat") == set().union(
        *(among(runs, COMPLETE) for runs in (good, handled, broken))
    )
    # What the filters say about failures is what the traces say.
    for run_id in everything:
        trace = load_trace(traces.storage, run_id)
        assert (bool(diagnose(trace).failures) or trace.error is not None) == (run_id in failed)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_run_of_an_earlier_version(traces, framework) -> None:
    """Such runs have no measured times and no categories."""
    script = [calls("add", a=1, b=1), ConnectionError("offline")]
    new_id = traces.run(framework, script, [add], raises=ConnectionError)
    new = traces.load(new_id, RunStatus.FAILED)

    metadata = {key: value for key, value in new.run.metadata.items() if key != "timing"}
    old_run = AgentRun(**{**new.run.model_dump(), "id": uuid4(), "metadata": metadata})
    traces.storage.save_run(old_run)
    added = {"timing"} | ({"name", "step_kind", "source"} if framework == "langgraph" else set())
    for event in traces.storage.get_events(new_id):
        payload = {key: value for key, value in event.payload.items() if key not in added}
        if "error" in payload:
            payload["error"] = {k: v for k, v in payload["error"].items() if k != "category"}
        old = {**event.model_dump(), "id": uuid4(), "run_id": old_run.id, "payload": payload}
        traces.storage.save_event(TraceEvent(**old))

    old = load_trace(traces.storage, old_run.id)
    assert old.issues == ()
    assert old.run_duration.source is DurationSource.DERIVED
    assert all(s.duration.source is DurationSource.DERIVED for s in old.spans if s.duration)
    assert [(s.kind, s.status, s.usage) for s in old.spans] == [
        (s.kind, s.status, s.usage) for s in new.spans
    ]
    assert tokens(old) == tokens(new)
    assert diagnose(old).category == "unclassified"
    assert Counter(f.origin for f in diagnose(old).failures) == Counter(
        f.origin for f in diagnose(new).failures
    )
    assert traces.find(has_failures=True, frameworks=[framework]) == {new_id, old_run.id}
    for text in traces.exports(old_run.id):
        assert read_trace(io.StringIO(text)).trace() == old
