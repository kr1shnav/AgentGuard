import asyncio
import copy
import inspect
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from uuid import UUID, uuid4

import pytest

pytest.importorskip("langchain_core")

from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.documents import Document
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.tools import tool

from agentguard.core.enums import EventType
from agentguard.integrations.langchain import (
    CallbackKind,
    Component,
    LangChainCallbackEvent,
    normalize_callback_event,
)
from agentguard.integrations.langchain.handler import AgentGuardCallbackHandler

K = CallbackKind
RUN_ID = UUID(int=1)
PARENT_ID = UUID(int=2)
ERROR = ValueError("bad")
# Deliberately not recorded; see the design document.
NOT_RECORDED = {"on_llm_new_token", "on_text", "on_stream_event"}

# Method, positional arguments, kind, component, data.
CALLS = [
    ("on_chain_start", ({"name": "s"}, {"a": 1}), K.CHAIN_START, Component.CHAIN, {"a": 1}),
    ("on_chain_end", ({"b": 1},), K.CHAIN_END, None, {"b": 1}),
    ("on_chain_error", (ERROR,), K.CHAIN_ERROR, None, ERROR),
    ("on_llm_start", ({"name": "s"}, ["p"]), K.LLM_START, Component.LLM, ["p"]),
    ("on_chat_model_start", ({"name": "s"}, [["m"]]), K.LLM_START, Component.CHAT_MODEL, [["m"]]),
    ("on_llm_end", ("result",), K.LLM_END, None, "result"),
    ("on_llm_error", (ERROR,), K.LLM_ERROR, None, ERROR),
    ("on_tool_start", ({"name": "s"}, "in"), K.TOOL_START, Component.TOOL, "in"),
    ("on_tool_end", ("out",), K.TOOL_END, None, "out"),
    ("on_tool_error", (ERROR,), K.TOOL_ERROR, None, ERROR),
    ("on_retriever_start", ({"name": "s"}, "q"), K.RETRIEVER_START, Component.RETRIEVER, "q"),
    ("on_retriever_end", (["d"],), K.RETRIEVER_END, None, ["d"]),
    ("on_retriever_error", (ERROR,), K.RETRIEVER_ERROR, None, ERROR),
    ("on_retry", ("state",), K.RETRY, None, "state"),
    ("on_custom_event", ("s", {"c": 1}), K.CUSTOM_EVENT, None, {"c": 1}),
    ("on_agent_action", ("action",), K.AGENT_ACTION, None, "action"),
    ("on_agent_finish", ("finish",), K.AGENT_FINISH, None, "finish"),
]
METHODS = [call[0] for call in CALLS]


class Capture:
    """A handler together with everything it forwarded."""

    def __init__(self) -> None:
        self.events: list[LangChainCallbackEvent] = []
        self.failures: list[Exception] = []
        self.handler = AgentGuardCallbackHandler(self.events.append, self.failures.append)
        self.config: Any = {"callbacks": [self.handler]}

    def kinds(self) -> list[CallbackKind]:
        return [event.kind for event in self.events]


@pytest.fixture
def capture() -> Capture:
    return Capture()


def callbacks_of(cls: type) -> set[str]:
    return {name for name, _ in inspect.getmembers(cls, callable) if name.startswith("on_")}


def test_every_upstream_callback_is_recorded_or_deliberately_ignored() -> None:
    assert callbacks_of(BaseCallbackHandler) - NOT_RECORDED == set(METHODS)
    assert set(METHODS) <= set(vars(AgentGuardCallbackHandler))
    # Tokens are timed, but not recorded.
    assert NOT_RECORDED & set(vars(AgentGuardCallbackHandler)) == {"on_llm_new_token"}
    assert {call[2] for call in CALLS} == set(K)


@pytest.mark.parametrize("method", METHODS)
def test_signature_matches_upstream(method: str) -> None:
    def shape(cls: type) -> list[tuple[str, Any, Any]]:
        parameters = inspect.signature(getattr(cls, method)).parameters.values()
        return [(item.name, item.kind, item.default) for item in parameters]

    assert shape(AgentGuardCallbackHandler) == shape(BaseCallbackHandler)
    assert not inspect.iscoroutinefunction(getattr(AgentGuardCallbackHandler, method))


def test_dispatch_flags() -> None:
    assert AgentGuardCallbackHandler.run_inline is True
    assert AgentGuardCallbackHandler.raise_error is False


@pytest.mark.parametrize(("method", "args", "kind", "component", "data"), CALLS)
def test_direct_call(
    capture: Capture, method: str, args: Any, kind: CallbackKind, component: Any, data: Any
) -> None:
    before = datetime.now(timezone.utc)
    getattr(capture.handler, method)(*args, run_id=RUN_ID, parent_run_id=PARENT_ID)
    (event,) = capture.events

    assert (event.kind, event.component, event.data) == (kind, component, data)
    assert (event.run_id, event.parent_run_id) == (RUN_ID, PARENT_ID)
    assert event.name == ("s" if kind.is_start or kind is K.CUSTOM_EVENT else None)
    assert before <= event.timestamp <= datetime.now(timezone.utc)
    assert event.timestamp.utcoffset() is not None
    assert event.extra == {}
    assert capture.failures == []


def test_context_and_extra_are_forwarded(capture: Capture) -> None:
    capture.handler.on_tool_start(
        {"name": "s"},
        "{'a': 1}",
        run_id=RUN_ID,
        tags=["t"],
        metadata={"m": 1},
        inputs={"a": 1},
        name="given",
        tool_call_id="c1",
        invocation_params={"model": "x"},
        color="green",
    )
    (event,) = capture.events
    assert (event.name, event.data) == ("given", {"a": 1})
    assert (event.tags, event.metadata) == (["t"], {"m": 1})
    assert event.extra == {"tool_call_id": "c1", "invocation_params": {"model": "x"}}


class BrokenDict(dict):
    def get(self, *args: Any) -> Any:
        raise RuntimeError


@pytest.mark.parametrize(
    ("serialized", "name"),
    [
        ({"name": "n", "id": ["a", "b"]}, "n"),
        ({"name": None, "id": ["a", "b"]}, "b"),
        ({"id": []}, None),
        ({"id": "text"}, None),
        ({"id": [1]}, None),
        ({}, None),
        (None, None),
        ("text", None),
        (BrokenDict(), None),
    ],
)
def test_name_from_serialized(capture: Capture, serialized: Any, name: str | None) -> None:
    capture.handler.on_chain_start(serialized, {}, run_id=RUN_ID, name=None)
    assert capture.events[0].name == name
    assert capture.failures == []


@pytest.mark.parametrize(("method", "args"), [call[:2] for call in CALLS])
@pytest.mark.parametrize("error", [RuntimeError("sink"), NotImplementedError("sink")])
def test_sink_failure_is_reported_and_isolated(method: str, args: Any, error: Exception) -> None:
    failures: list[Exception] = []
    handler = AgentGuardCallbackHandler(raiser(error), failures.append)
    getattr(handler, method)(*args, run_id=RUN_ID)
    assert failures == [error]


def raiser(error: BaseException) -> Callable[[Any], None]:
    def raise_error(_: Any) -> None:
        raise error

    return raise_error


def test_failure_which_cannot_be_reported_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    handler = AgentGuardCallbackHandler(raiser(ValueError("secret")), raiser(TypeError("secret")))
    with caplog.at_level(logging.ERROR):
        handler.on_chain_end({}, run_id=RUN_ID)
    assert "ValueError" in caplog.text and "TypeError" in caplog.text
    assert "secret" not in caplog.text


def test_process_control_exceptions_propagate() -> None:
    failures: list[Exception] = []
    handler = AgentGuardCallbackHandler(raiser(KeyboardInterrupt()), failures.append)
    with pytest.raises(KeyboardInterrupt):
        handler.on_chain_end({}, run_id=RUN_ID)
    assert failures == []


def test_copies_are_the_same_handler() -> None:
    lock = Lock()  # Cannot be deep-copied.
    handler = AgentGuardCallbackHandler(lambda event: lock.locked() and None, lambda error: None)
    config = copy.deepcopy({"callbacks": [handler]})
    assert config["callbacks"][0] is handler
    assert copy.copy(handler) is handler
    assert CallbackManager([handler]).copy().handlers == [handler]


def test_real_sink_failure_does_not_disturb_execution() -> None:
    failures: list[Exception] = []
    handler = AgentGuardCallbackHandler(raiser(RuntimeError("sink")), failures.append)
    model = FakeListChatModel(responses=["hi"])
    assert model.invoke("q", {"callbacks": [handler]}).content == "hi"
    assert len(failures) == 2


def test_real_nested_chain(capture: Capture) -> None:
    def inner(value: int) -> int:
        dispatch_custom_event("progress", {"value": value})
        return value + 1

    chain = RunnableLambda(inner, name="first") | RunnableLambda(lambda x: x * 2, name="second")
    config = {**capture.config, "tags": ["t"], "metadata": {"m": 1}, "run_name": "root"}
    assert chain.invoke(1, config) == 4

    root, first, custom, first_end, second, _, root_end = capture.events
    assert capture.kinds() == [
        K.CHAIN_START,
        K.CHAIN_START,
        K.CUSTOM_EVENT,
        K.CHAIN_END,
        K.CHAIN_START,
        K.CHAIN_END,
        K.CHAIN_END,
    ]
    assert [root.name, first.name, custom.name, second.name] == [
        "root",
        "first",
        "progress",
        "second",
    ]
    assert root.parent_run_id is None and root.run_id == root_end.run_id
    assert first.parent_run_id == second.parent_run_id == root.run_id
    assert custom.run_id == first.run_id == first_end.run_id
    assert root.tags == ["t"] and root.metadata["m"] == 1
    assert (root.data, first_end.data, root_end.data) == (1, 2, 4)


def test_real_chain_error(capture: Capture) -> None:
    def fail(_: Any) -> None:
        raise ERROR

    with pytest.raises(ValueError, match="bad"):
        RunnableLambda(fail).invoke(1, capture.config)
    assert capture.kinds() == [K.CHAIN_START, K.CHAIN_ERROR]
    assert capture.events[1].data is ERROR


@tool
def divide(a: int, b: int) -> float:
    """Divide two numbers."""
    return a / b


def test_real_tool(capture: Capture) -> None:
    call = {"type": "tool_call", "name": "divide", "id": "c1", "args": {"a": 1, "b": 2}}
    divide.invoke(call, capture.config)
    with pytest.raises(ZeroDivisionError):
        divide.invoke({**call, "args": {"a": 1, "b": 0}}, capture.config)

    start, end, _, error = capture.events
    assert capture.kinds() == [K.TOOL_START, K.TOOL_END, K.TOOL_START, K.TOOL_ERROR]
    assert (start.name, start.data) == ("divide", {"a": 1, "b": 2})
    assert start.extra["tool_call_id"] == error.extra["tool_call_id"] == "c1"
    assert end.data.tool_call_id == "c1"


@pytest.mark.parametrize(
    ("model", "component"),
    [
        (FakeListChatModel(responses=["hi"]), Component.CHAT_MODEL),
        (FakeListLLM(responses=["hi"]), Component.LLM),
    ],
    ids=["chat", "text"],
)
def test_real_model(capture: Capture, model: Any, component: Component) -> None:
    model.invoke("q", capture.config)
    start, end = capture.events
    assert (start.component, end.component) == (component, None)
    assert start.name == type(model).__name__
    assert "invocation_params" in start.extra
    normalized = normalize_callback_event(end, run_id=uuid4())
    assert normalized.event_type == EventType.LLM_COMPLETED
    assert "malformed" not in normalized.payload


class Retriever(BaseRetriever):
    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        if not query:
            raise ERROR
        return [Document(query)]


def test_real_retriever(capture: Capture) -> None:
    documents = Retriever().invoke("q", capture.config)
    with pytest.raises(ValueError):
        Retriever().invoke("", capture.config)
    start, end, _, error = capture.events
    assert (start.name, start.data, start.component) == ("Retriever", "q", Component.RETRIEVER)
    assert end.data == documents
    assert (error.kind, error.data) == (K.RETRIEVER_ERROR, ERROR)


def test_real_parallel_and_async_execution(capture: Capture) -> None:
    parallel = RunnableParallel(a=RunnableLambda(lambda x: x), b=RunnableLambda(lambda x: -x))
    assert parallel.invoke(1, capture.config) == {"a": 1, "b": -1}
    assert asyncio.run(parallel.ainvoke(1, capture.config)) == {"a": 1, "b": -1}

    assert len(capture.events) == 12 and capture.failures == []
    for half in (capture.events[:6], capture.events[6:]):
        root = half[0]
        assert half[-1].run_id == root.run_id
        assert [e.parent_run_id for e in half if e.run_id != root.run_id] == [root.run_id] * 4


def test_first_token_ignores_empty_chunks_and_unknown_runs(capture: Capture) -> None:
    run_id = uuid4()
    handler = capture.handler
    handler.on_llm_new_token("early", run_id=run_id)
    handler.on_llm_start({}, ["x"], run_id=run_id)
    handler.on_llm_new_token("", run_id=run_id)
    handler.on_llm_error(ValueError(), run_id=run_id)
    assert set(capture.events[-1].timing) == {"duration_seconds"}
    handler.on_llm_start({}, ["x"], run_id=run_id)
    handler.on_llm_new_token([{"type": "text"}], run_id=run_id)
    handler.on_llm_error(ValueError(), run_id=run_id)
    assert "time_to_first_token_seconds" in capture.events[-1].timing
    assert handler._clocks == {} and capture.failures == []
