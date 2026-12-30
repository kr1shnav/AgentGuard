"""Real LangChain components observed into a SQLite file."""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import TypedDict
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations.langchain import LangChainAdapter
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService

pytest.importorskip("langchain_core")

from langchain_core.callbacks import (
    BaseCallbackHandler,
    adispatch_custom_event,
    dispatch_custom_event,
)
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.tools import ToolException, tool


class Traces:
    """Observe runnables in one database and read back what was persisted."""

    def __init__(self, path):
        self.path = path
        self.storage = SQLiteStorageBackend(path)
        self.service = TracingService(self.storage, TraceRecorder())

    def observe(self, runnable, **config):
        adapter = LangChainAdapter(self.service)
        adapter.start(config=config)
        run_id = uuid4()
        return adapter.observe(runnable, run_id=run_id), run_id

    def events(self, run_id, status=RunStatus.COMPLETED):
        """Return the events between the lifecycle events after checking the invariants."""
        run = self.service.get_run(run_id)
        events = self.service.get_events(run_id)
        assert run.status is status
        assert run.metadata["observation"] == {
            "failure_count": 0,
            "anomaly_count": 0,
            "incomplete_steps": [],
        }
        assert [event.sequence for event in events] == list(range(1, len(events) + 1))
        assert events[0].event_type == EventType.RUN_STARTED
        assert (
            events[-1].event_type
            == {
                RunStatus.COMPLETED: EventType.RUN_COMPLETED,
                RunStatus.FAILED: EventType.RUN_FAILED,
            }[status]
        )
        return events[1:-1]


@pytest.fixture
def traces(tmp_path):
    traces = Traces(tmp_path / "traces.sqlite")
    yield traces
    traces.storage.close()


def outline(events):
    return [(event.event_type, event.payload["name"]) for event in events]


def tree(events):
    """Return ``(name, parent name)`` for every started step."""
    started = [event for event in events if event.event_type.endswith("_started")]
    names = {str(event.step_id): event.payload["name"] for event in started}
    assert len(names) == len(started)
    return sorted(
        (event.payload["name"], names.get(event.payload["parent_step_id"], "")) for event in started
    )


def named(events, name, event_type):
    return [e for e in events if e.payload["name"] == name and e.event_type == event_type]


class FailingChatModel(FakeListChatModel):
    def _call(self, *args, **kwargs):
        raise RuntimeError("model unavailable")


class StaticRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        return [Document(page_content=f"about {query}", metadata={"source": "a.txt"})]


@tool
def divide(a: int, b: int) -> float:
    """Divide a by b."""
    return a / b


@tool
def refuse(reason: str) -> str:
    """Refuse to work."""
    raise ToolException(reason)


refuse.handle_tool_error = True


def answer_chain():
    model = FakeListChatModel(responses=["Paris"])
    return ChatPromptTemplate.from_template("Capital of {country}?") | model | StrOutputParser()


CHAIN_TREE = [
    ("ChatPromptTemplate", "RunnableSequence"),
    ("FakeListChatModel", "RunnableSequence"),
    ("RunnableSequence", ""),
    ("StrOutputParser", "RunnableSequence"),
]


def test_nested_chains_form_a_tree(traces) -> None:
    leaf = RunnableLambda(lambda value: value + 1, name="leaf")
    middle = RunnableLambda(lambda value: leaf.invoke(value) * 2, name="middle")
    root = RunnableLambda(lambda value: middle.invoke(value) - 1, name="root")
    handle, run_id = traces.observe(root)

    assert handle.invoke(1) == 3

    events = traces.events(run_id)
    assert outline(events) == [
        (EventType.STEP_STARTED, "root"),
        (EventType.STEP_STARTED, "middle"),
        (EventType.STEP_STARTED, "leaf"),
        (EventType.STEP_COMPLETED, "leaf"),
        (EventType.STEP_COMPLETED, "middle"),
        (EventType.STEP_COMPLETED, "root"),
    ]
    assert tree(events) == [("leaf", "middle"), ("middle", "root"), ("root", "")]
    for start, end in zip(events[:3], reversed(events[3:]), strict=True):
        assert start.step_id == end.step_id
        assert start.payload["parent_step_id"] == end.payload["parent_step_id"]


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
def test_prompt_model_parser(traces, method) -> None:
    handle, run_id = traces.observe(answer_chain())
    value = {"country": "France"}

    async def execute():
        if method == "ainvoke":
            return await handle.ainvoke(value)
        return "".join([chunk async for chunk in handle.astream(value)])

    if method == "invoke":
        result = handle.invoke(value)
    elif method == "stream":
        chunks = list(handle.stream(value))
        assert len(chunks) > 1
        result = "".join(chunks)
    else:
        result = asyncio.run(execute())

    assert result == "Paris"
    events = traces.events(run_id)
    assert tree(events) == CHAIN_TREE
    assert len(events) == 8
    (started,) = named(events, "FakeListChatModel", EventType.LLM_STARTED)
    (completed,) = named(events, "FakeListChatModel", EventType.LLM_COMPLETED)
    assert started.payload["step_kind"] == completed.payload["step_kind"] == "chat_model"
    assert started.payload["input"][0][0]["content"] == "Capital of France?"
    assert completed.payload["output"]["generations"][0][0]["content"] == "Paris"
    (root,) = named(events, "RunnableSequence", EventType.STEP_COMPLETED)
    assert root.payload["output"] == "Paris"


def test_tool_success_and_failure(traces) -> None:
    call = {"type": "tool_call", "name": "divide", "id": "call-1", "args": {"a": 6, "b": 3}}
    handle, run_id = traces.observe(divide)
    assert handle.invoke(call).content == "2.0"
    started, completed = traces.events(run_id)
    assert (started.event_type, completed.event_type) == (
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    )
    assert started.payload["input"] == {"a": 6, "b": 3}
    assert completed.payload["output"]["content"] == "2.0"
    assert started.payload["tool_call_id"] == completed.payload["tool_call_id"] == "call-1"

    handle, run_id = traces.observe(divide)
    with pytest.raises(ZeroDivisionError):
        handle.invoke({**call, "args": {"a": 1, "b": 0}})
    _, failed = traces.events(run_id, RunStatus.FAILED)
    assert failed.event_type == EventType.TOOL_FAILED
    assert failed.payload["error"]["type"] == "ZeroDivisionError"
    assert "handled" not in failed.payload


def test_handled_tool_error_fails_the_tool_but_not_the_run(traces) -> None:
    call = {"type": "tool_call", "name": "refuse", "id": "call-2", "args": {"reason": "no"}}
    handle, run_id = traces.observe(refuse)
    assert handle.invoke(call).status == "error"
    failed = traces.events(run_id)[-1]
    assert failed.event_type == EventType.TOOL_FAILED
    assert failed.payload["handled"] is True
    assert failed.payload["tool_call_id"] == "call-2"


def test_tool_calling_a_nested_chain(traces) -> None:
    chain = answer_chain()

    @tool
    def capital(country: str) -> str:
        """Find a capital."""
        return chain.invoke({"country": country})

    handle, run_id = traces.observe(RunnableLambda(capital.invoke, name="agent"))
    assert handle.invoke({"country": "France"}) == "Paris"
    assert tree(traces.events(run_id)) == sorted(
        [("agent", ""), ("capital", "agent")]
        + [(name, parent or "capital") for name, parent in CHAIN_TREE]
    )


def test_retriever(traces) -> None:
    handle, run_id = traces.observe(StaticRetriever() | (lambda documents: len(documents)))
    assert handle.invoke("cats") == 1
    events = traces.events(run_id)
    (started,) = named(events, "StaticRetriever", EventType.STEP_STARTED)
    (completed,) = named(events, "StaticRetriever", EventType.STEP_COMPLETED)
    assert started.payload["step_kind"] == completed.payload["step_kind"] == "retriever"
    assert started.payload["input"] == "cats"
    (document,) = completed.payload["output"]
    assert document["page_content"] == "about cats"
    assert document["metadata"] == {"source": "a.txt"}


def test_model_failure(traces) -> None:
    handle, run_id = traces.observe(FailingChatModel(responses=[]) | StrOutputParser())
    with pytest.raises(RuntimeError, match="model unavailable"):
        handle.invoke("hello")
    events = traces.events(run_id, RunStatus.FAILED)
    assert [event_type for event_type, _ in outline(events)] == [
        EventType.STEP_STARTED,
        EventType.LLM_STARTED,
        EventType.LLM_FAILED,
        EventType.STEP_FAILED,
    ]
    assert events[2].payload["error"] == {"type": "RuntimeError", "message": "model unavailable"}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_parallel_branches(traces, asynchronous) -> None:
    parallel = RunnableParallel(
        answer=answer_chain(), length=RunnableLambda(lambda value: len(value), name="length")
    )
    handle, run_id = traces.observe(parallel)
    value = {"country": "France"}
    result = asyncio.run(handle.ainvoke(value)) if asynchronous else handle.invoke(value)
    assert result == {"answer": "Paris", "length": 1}
    root = "RunnableParallel<answer,length>"
    assert tree(traces.events(run_id)) == sorted(
        [(root, ""), ("length", root)] + [(name, parent or root) for name, parent in CHAIN_TREE]
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_batch_inside_a_step(traces, asynchronous) -> None:
    item = RunnableLambda(lambda value: value * 10, name="item")

    async def abatch(values):
        return await item.abatch(values)

    step = abatch if asynchronous else item.batch
    handle, run_id = traces.observe(RunnableLambda(step, name="root"))
    values = [1, 2, 3, 4]
    result = asyncio.run(handle.ainvoke(values)) if asynchronous else handle.invoke(values)
    assert result == [10, 20, 30, 40]
    events = traces.events(run_id)
    assert tree(events) == [("item", "root")] * 4 + [("root", "")]
    inputs = {e.step_id: e.payload["input"] for e in named(events, "item", EventType.STEP_STARTED)}
    outputs = {
        e.step_id: e.payload["output"] for e in named(events, "item", EventType.STEP_COMPLETED)
    }
    assert {step_id: value * 10 for step_id, value in inputs.items()} == outputs


def test_retry_records_every_attempt(traces) -> None:
    attempts = []

    def flaky(value):
        attempts.append(value)
        if len(attempts) < 3:
            raise ConnectionError(f"attempt {len(attempts)}")
        return value

    runnable = RunnableLambda(flaky, name="flaky").with_retry(
        stop_after_attempt=3, wait_exponential_jitter=False
    )
    handle, run_id = traces.observe(runnable)
    assert handle.invoke(1) == 1
    events = traces.events(run_id)
    assert Counter(event.event_type for event in events) == {
        EventType.STEP_STARTED: 4,  # The retrying runnable and three attempts.
        EventType.STEP_FAILED: 2,
        EventType.STEP_COMPLETED: 2,
    }
    failures = [e for e in events if e.event_type == EventType.STEP_FAILED]
    assert [e.payload["error"]["message"] for e in failures] == ["attempt 1", "attempt 2"]


def test_fallback_after_model_failure_completes_the_run(traces) -> None:
    backup = FakeListChatModel(responses=["backup"], name="backup")
    handle, run_id = traces.observe(
        FailingChatModel(responses=[], name="primary").with_fallbacks([backup])
    )
    assert handle.invoke("hello").content == "backup"
    events = traces.events(run_id)
    assert len(named(events, "primary", EventType.LLM_FAILED)) == 1
    assert len(named(events, "backup", EventType.LLM_COMPLETED)) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_custom_events_belong_to_the_dispatching_step(traces, asynchronous) -> None:
    def work(value):
        dispatch_custom_event("progress", {"percent": 50})
        return value

    async def awork(value):
        await adispatch_custom_event("progress", {"percent": 50})
        return value

    runnable = RunnableLambda(awork if asynchronous else work, name="work")
    handle, run_id = traces.observe(runnable)
    asyncio.run(handle.ainvoke(1)) if asynchronous else handle.invoke(1)
    started, custom, _ = traces.events(run_id)
    assert custom.event_type == EventType.CUSTOM
    assert custom.payload["name"] == "progress"
    assert custom.payload["data"] == {"percent": 50}
    assert custom.step_id == started.step_id


# LangGraph


class State(TypedDict):
    value: int


def compiled_graph(node):
    graph = pytest.importorskip("langgraph.graph")
    builder = graph.StateGraph(State)
    builder.add_node("work", node)
    builder.add_edge(graph.START, "work")
    builder.add_edge("work", graph.END)
    return builder.compile()


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
def test_compiled_graph_as_the_observed_runnable(traces, method) -> None:
    increment = RunnableLambda(lambda value: value + 1, name="increment")
    graph = compiled_graph(lambda state: {"value": increment.invoke(state["value"])})
    handle, run_id = traces.observe(graph)

    async def execute():
        if method == "ainvoke":
            return await handle.ainvoke({"value": 1})
        return [item async for item in handle.astream({"value": 1}, stream_mode="values")][-1]

    if method == "invoke":
        result = handle.invoke({"value": 1})
    elif method == "stream":
        result = list(handle.stream({"value": 1}, stream_mode="values"))[-1]
    else:
        result = asyncio.run(execute())

    assert result == {"value": 2}
    assert tree(traces.events(run_id)) == [
        ("LangGraph", ""),
        ("increment", "work"),
        ("work", "LangGraph"),
    ]


def test_tool_calling_agent_graph(traces) -> None:
    graph = pytest.importorskip("langgraph.graph")
    prebuilt = pytest.importorskip("langgraph.prebuilt")
    call = {"name": "divide", "args": {"a": 6, "b": 3}, "id": "call-3"}
    model = GenericFakeChatModel(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("It is 2")])
    )
    builder = graph.StateGraph(graph.MessagesState)
    builder.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
    builder.add_node("tools", prebuilt.ToolNode([divide]))
    builder.add_edge(graph.START, "model")
    builder.add_conditional_edges("model", prebuilt.tools_condition)
    builder.add_edge("tools", "model")
    handle, run_id = traces.observe(builder.compile())

    result = handle.invoke({"messages": [HumanMessage("6 / 3?")]})

    assert result["messages"][-1].content == "It is 2"
    events = traces.events(run_id)
    assert ("divide", "tools") in tree(events)
    assert len(named(events, "GenericFakeChatModel", EventType.LLM_COMPLETED)) == 2
    (completed,) = named(events, "divide", EventType.TOOL_COMPLETED)
    assert completed.payload["tool_call_id"] == "call-3"


def test_observation_inside_a_graph_observed_by_the_langgraph_adapter(traces) -> None:
    """Both adapters are active at once, sharing the service and the database."""
    inner_ids = []

    def node(state):
        handle, run_id = traces.observe(answer_chain())
        inner_ids.append(run_id)
        return {"value": state["value"] + len(handle.invoke({"country": "France"}))}

    adapter = LangGraphAdapter(traces.service)
    adapter.start(config={"stream_mode": "updates"})
    outer_id = uuid4()
    adapter.observe(compiled_graph(node), run_id=outer_id).consume({"value": 1})

    outer = traces.service.get_events(outer_id)
    assert [event.sequence for event in outer] == [1, 2, 3]
    assert outer[1].payload["update"] == {"work": {"value": 6}}
    assert {event.payload["framework"] for event in (outer[0], outer[-1])} == {"langgraph"}
    assert tree(traces.events(inner_ids[0])) == CHAIN_TREE


def test_nested_observations_are_separate_runs(traces) -> None:
    inner_ids = []

    def work(value):
        handle, run_id = traces.observe(answer_chain())
        inner_ids.append(run_id)
        return handle.invoke(value)

    handle, outer_id = traces.observe(RunnableLambda(work, name="outer"))
    assert handle.invoke({"country": "France"}) == "Paris"

    outer, inner = traces.events(outer_id), traces.events(inner_ids[0])
    assert ("outer", "") in tree(outer)
    assert len([e for e in inner if e.event_type == EventType.LLM_COMPLETED]) == 1
    assert not {event.step_id for event in outer} & {event.step_id for event in inner}


# Persistence


def test_traces_survive_reopening_and_new_runs_can_be_added(tmp_path) -> None:
    first = Traces(tmp_path / "traces.sqlite")
    handle, run_id = first.observe(answer_chain(), agent_name="geographer")
    handle.invoke({"country": "France"})
    expected_run = first.service.get_run(run_id)
    expected_events = first.service.get_events(run_id)
    first.storage.close()

    second = Traces(first.path)
    try:
        assert second.service.get_run(run_id) == expected_run
        assert second.service.get_events(run_id) == expected_events
        assert expected_run.agent_name == "geographer"
        assert tree(second.events(run_id)) == CHAIN_TREE

        handle, other_id = second.observe(divide)
        handle.invoke({"a": 1, "b": 1})
        assert len(second.events(other_id)) == 2
        assert set(second.storage.list_run_ids()) == {run_id, other_id}
        assert second.service.get_events(run_id) == expected_events
    finally:
        second.storage.close()


class ChainNames(BaseCallbackHandler):
    def __init__(self):
        self.names = []

    def on_chain_start(self, *args, **kwargs):
        self.names.append(kwargs["name"])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_enclosing_callbacks_are_still_inherited(traces, asynchronous) -> None:
    handle, run_id = traces.observe(RunnableLambda(lambda value: value + 1, name="inner"))
    outer = ChainNames()

    if asynchronous:

        async def call(value):
            return await handle.ainvoke(value)

        runnable = RunnableLambda(call, name="outer")
        assert asyncio.run(runnable.ainvoke(1, {"callbacks": [outer]})) == 2
    else:
        runnable = RunnableLambda(lambda value: handle.invoke(value), name="outer")
        assert runnable.invoke(1, {"callbacks": [outer]}) == 2

    assert outer.names == ["outer", "inner"]
    started = traces.events(run_id)[0].payload
    assert started["parent_step_id"] is None
    assert started["source"]["parent_execution_id"] is not None


def test_model_observed_in_a_node_still_streams_tokens(traces) -> None:
    from langgraph.graph import END, START, MessagesState, StateGraph

    handle, _ = traces.observe(FakeListChatModel(responses=["abc"]))
    builder = StateGraph(MessagesState)
    builder.add_node("model", lambda state: {"messages": [handle.invoke(state["messages"])]})
    builder.add_edge(START, "model")
    builder.add_edge("model", END)

    chunks = builder.compile().stream({"messages": [("user", "hi")]}, stream_mode="messages")

    assert [chunk.content for chunk, _ in chunks if chunk.content] == ["a", "b", "c"]


@pytest.mark.parametrize("capture_io", [True, False])
def test_streamed_chains_record_their_input_when_they_end(traces, capture_io) -> None:
    first = RunnableLambda(lambda value: value + 1, name="first")
    second = RunnableLambda(lambda value: value * 2, name="second")
    handle, run_id = traces.observe(first | second, capture_io=capture_io)

    assert list(handle.stream(3)) == [8]

    ended = [e for e in traces.events(run_id) if e.event_type == EventType.STEP_COMPLETED]
    inputs = {event.payload["name"]: event.payload.get("input") for event in ended}
    expected = {"RunnableSequence": 3, "first": 3, "second": 4}
    assert inputs == (expected if capture_io else dict.fromkeys(expected))


def test_api_key_configured_for_a_graph_is_not_stored(traces) -> None:
    from langgraph.graph import END, START, MessagesState, StateGraph

    builder = StateGraph(MessagesState)
    builder.add_node("noop", lambda state: {})
    builder.add_edge(START, "noop")
    builder.add_edge("noop", END)
    handle, run_id = traces.observe(builder.compile(), capture_io=False)
    handle.invoke({"messages": []}, {"configurable": {"api_key": "s3cret", "thread_id": "t1"}})

    stored = "".join(event.model_dump_json() for event in traces.events(run_id))
    assert "s3cret" not in stored
    assert "t1" in stored


def test_answer_from_the_cache_is_marked(traces) -> None:
    from langchain_core.caches import InMemoryCache

    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    answers = iter([AIMessage("hi", usage_metadata=usage)])
    model = GenericFakeChatModel(messages=answers, cache=InMemoryCache())
    marks = []
    for _ in range(2):
        handle, run_id = traces.observe(model)
        assert handle.invoke("x").content == "hi"
        end = traces.events(run_id)[-1].payload
        assert end["usage"] == usage
        marks.append(end.get("cached", False))
    assert marks == [False, True]


def test_time_to_first_token_is_measured_for_streams_only(traces) -> None:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    chunks = [
        AIMessageChunk(""),
        AIMessageChunk("", tool_call_chunks=[{"name": "t", "args": "", "id": "1", "index": 0}]),
        AIMessageChunk("late"),
    ]

    class Streaming(BaseChatModel):
        count: int = 3

        @property
        def _llm_type(self):
            return "streaming"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            for message in chunks[: self.count]:
                yield ChatGenerationChunk(message=message)

    def timing(model):
        handle, run_id = traces.observe(model)
        list(handle.stream("x"))
        return traces.events(run_id)[-1].payload["timing"]

    measured = timing(Streaming())
    assert 0 < measured["time_to_first_token_seconds"] <= measured["duration_seconds"]
    assert "time_to_first_token_seconds" not in timing(Streaming(count=1))
    handle, run_id = traces.observe(FakeListChatModel(responses=["x"]))
    handle.invoke("x")
    assert set(traces.events(run_id)[-1].payload["timing"]) == {"duration_seconds"}
