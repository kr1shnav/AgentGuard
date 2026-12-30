"""Real LangGraph coverage for the optional adapter."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType, RunStatus
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.storage import SQLiteStorageBackend
from agentguard.tracing import TraceRecorder, TracingService


class State(TypedDict):
    value: int


def service_for(path: Path) -> tuple[TracingService, SQLiteStorageBackend]:
    storage = SQLiteStorageBackend(path)
    return TracingService(storage, TraceRecorder()), storage


def graph_with_nodes() -> object:
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(State)
    builder.add_node("first", lambda state: {"value": state["value"] + 1})
    builder.add_node("second", lambda state: {"value": state["value"] * 2})
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile()


def test_real_basic_and_multi_node_graph(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")

    service, storage = service_for(tmp_path / "basic.sqlite")
    run_id = uuid4()
    handle = LangGraphAdapter(service)
    handle.start(config={"stream_mode": "updates", "agent_name": "real-graph"})
    observation = handle.observe(graph_with_nodes(), run_id=run_id)

    observation.consume({"value": 2})
    events = service.get_events(run_id)

    assert service.get_run(run_id).status is RunStatus.COMPLETED
    assert events[0].event_type == EventType.RUN_STARTED
    assert events[-1].event_type == EventType.RUN_COMPLETED
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    assert len([event for event in events if event.event_type == EventType.STEP_COMPLETED]) == 2
    assert service.get_run(run_id).metadata["timing"]["duration_seconds"] > 0
    assert events[1].payload["update"] == {"first": {"value": 3}}
    assert events[2].payload["update"] == {"second": {"value": 6}}
    storage.close()


def test_real_async_graph_records_ordered_events(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    service, storage = service_for(tmp_path / "async.sqlite")
    run_id = uuid4()
    adapter = LangGraphAdapter(service)
    adapter.start(config={"stream_mode": "updates"})
    observation = adapter.observe(graph_with_nodes(), run_id=run_id)

    async def run() -> None:
        await observation.aconsume({"value": 1})

    import asyncio

    asyncio.run(run())
    events = service.get_events(run_id)
    assert events[-1].event_type == EventType.RUN_COMPLETED
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    storage.close()


def test_messages_mode_with_real_langchain_model(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    fake_models = pytest.importorskip("langchain_core.language_models.fake_chat_models")
    from langchain_core.messages import HumanMessage
    from langgraph.graph import END, START, StateGraph

    class MessageState(TypedDict):
        messages: list

    model = fake_models.FakeListChatModel(responses=["hello"])
    builder = StateGraph(MessageState)
    builder.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
    builder.add_edge(START, "model")
    builder.add_edge("model", END)
    graph = builder.compile()
    service, storage = service_for(tmp_path / "messages.sqlite")
    run_id = uuid4()
    adapter = LangGraphAdapter(service)
    adapter.start(config={"stream_mode": "messages"})

    adapter.observe(graph, run_id=run_id).consume({"messages": [HumanMessage(content="hi")]})

    events = service.get_events(run_id)
    assert any(event.event_type == EventType.AGENT_MESSAGE for event in events)
    storage.close()


def test_graph_error_propagates_and_persists_failure(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(State)
    builder.add_node("explode", lambda state: (_ for _ in ()).throw(ValueError("boom")))
    builder.add_edge(START, "explode")
    builder.add_edge("explode", END)
    graph = builder.compile()
    service, storage = service_for(tmp_path / "error.sqlite")
    run_id = uuid4()
    adapter = LangGraphAdapter(service)
    adapter.start()

    with pytest.raises(ValueError, match="boom"):
        adapter.observe(graph, run_id=run_id).consume({"value": 0})

    assert service.get_run(run_id).status is RunStatus.FAILED
    assert service.get_events(run_id)[-1].event_type == EventType.RUN_FAILED
    storage.close()


def test_persisted_trace_survives_service_reopen(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    database = tmp_path / "reopen.sqlite"
    service, storage = service_for(database)
    run_id = uuid4()
    adapter = LangGraphAdapter(service)
    adapter.start()
    adapter.observe(graph_with_nodes(), run_id=run_id).consume({"value": 3})
    storage.close()

    reopened_storage = SQLiteStorageBackend(database)
    reopened = TracingService(reopened_storage, TraceRecorder())
    events = reopened.get_events(run_id)
    assert events[0].event_type == EventType.RUN_STARTED
    assert events[-1].event_type == EventType.RUN_COMPLETED
    assert len(events) == 4
    reopened_storage.close()


@pytest.mark.parametrize("mode", ["updates", "values", ["updates", "values"]])
def test_interrupted_graph_completes_and_can_be_resumed(tmp_path: Path, mode) -> None:
    pytest.importorskip("langgraph")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    class State(TypedDict):
        value: str

    builder = StateGraph(State)
    builder.add_node("ask", lambda state: {"value": interrupt({"question": "ok?"})})
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    service, storage = service_for(tmp_path / "interrupt.sqlite")
    adapter = LangGraphAdapter(service)
    adapter.start(
        config={"stream_mode": mode, "graph_config": {"configurable": {"thread_id": "1"}}}
    )
    first, second = uuid4(), uuid4()

    adapter.observe(graph, run_id=first).consume({"value": ""})
    adapter.observe(graph, run_id=second).consume(Command(resume="yes"))

    assert service.get_run(first).status is RunStatus.COMPLETED
    events = service.get_events(first)
    assert EventType.STEP_COMPLETED not in {event.event_type for event in events}
    assert "ok?" in str([event.payload for event in events])
    assert "yes" in str([event.payload for event in service.get_events(second)])
    storage.close()


def test_failed_graph_records_the_error_type_only(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    from langgraph.graph import START, StateGraph

    class State(TypedDict):
        value: int

    def fail(state):
        raise ValueError("private detail")

    builder = StateGraph(State)
    builder.add_node("fail", fail)
    builder.add_edge(START, "fail")
    service, storage = service_for(tmp_path / "failed.sqlite")
    run_id = uuid4()
    with pytest.raises(ValueError, match="private detail"):
        LangGraphAdapter(service).observe(builder.compile(), run_id=run_id).consume({"value": 1})
    terminal = service.get_events(run_id)[-1]
    assert terminal.event_type == EventType.RUN_FAILED
    assert terminal.payload == {"framework": "langgraph", "error": {"type": "ValueError"}}
    storage.close()
