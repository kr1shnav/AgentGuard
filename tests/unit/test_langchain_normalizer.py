import json
import subprocess
import sys
from datetime import datetime, timezone, tzinfo
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4, uuid5

import pytest

from agentguard.core.enums import EventType
from agentguard.integrations.exceptions import AdapterError
from agentguard.integrations.langchain import (
    CallbackKind,
    Component,
    LangChainCallbackEvent,
    LangChainNormalizationError,
    derive_step_id,
    normalize_callback_event,
)

RUN_ID = UUID(int=1)
SOURCE_ID = UUID(int=2)
PARENT_ID = UUID(int=3)
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)
SECRET = "sensitive-content"
K = CallbackKind


def record(kind: Any = K.CHAIN_START, **fields: Any) -> LangChainCallbackEvent:
    return LangChainCallbackEvent(
        **{"kind": kind, "run_id": SOURCE_ID, "timestamp": STAMP, **fields}
    )


def payload(kind: CallbackKind, *, capture_io: bool = True, **fields: Any) -> dict[str, Any]:
    event = normalize_callback_event(record(kind, **fields), run_id=RUN_ID, capture_io=capture_io)
    json.dumps(event.payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return event.payload


class Message:
    """A stand-in for a LangChain message."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)

    def model_dump(self) -> dict[str, Any]:
        return dict(self.__dict__)


def llm_result(*generations: Any, llm_output: Any = None) -> SimpleNamespace:
    return SimpleNamespace(generations=[list(generations)], llm_output=llm_output)


def chat(**fields: Any) -> SimpleNamespace:
    return SimpleNamespace(message=Message(type="ai", content="hi", **fields), text="hi")


@pytest.mark.parametrize(
    ("kind", "component", "event_type", "step_kind", "content_key"),
    [
        (K.CHAIN_START, Component.CHAIN, EventType.STEP_STARTED, "chain", "input"),
        (K.CHAIN_END, None, EventType.STEP_COMPLETED, "chain", "output"),
        (K.CHAIN_ERROR, None, EventType.STEP_FAILED, "chain", "error"),
        (K.RETRIEVER_START, None, EventType.STEP_STARTED, "retriever", "input"),
        (K.RETRIEVER_END, None, EventType.STEP_COMPLETED, "retriever", "output"),
        (K.RETRIEVER_ERROR, None, EventType.STEP_FAILED, "retriever", "error"),
        (K.LLM_START, Component.LLM, EventType.LLM_STARTED, "llm", "input"),
        (K.LLM_START, Component.CHAT_MODEL, EventType.LLM_STARTED, "chat_model", "input"),
        (K.LLM_END, Component.CHAT_MODEL, EventType.LLM_COMPLETED, "chat_model", "output"),
        (K.LLM_ERROR, None, EventType.LLM_FAILED, None, "error"),
        (K.TOOL_START, None, EventType.TOOL_STARTED, "tool", "input"),
        (K.TOOL_END, None, EventType.TOOL_COMPLETED, "tool", "output"),
        (K.TOOL_ERROR, None, EventType.TOOL_FAILED, "tool", "error"),
        (K.RETRY, None, EventType.CUSTOM, None, "retry"),
        (K.CUSTOM_EVENT, None, EventType.CUSTOM, None, "data"),
        (K.AGENT_ACTION, None, EventType.CUSTOM, None, "data"),
        (K.AGENT_FINISH, None, EventType.CUSTOM, None, "data"),
    ],
)
def test_mapping(
    kind: CallbackKind,
    component: Component | None,
    event_type: EventType,
    step_kind: str | None,
    content_key: str,
) -> None:
    data = ValueError("bad") if kind.is_error else llm_result() if kind is K.LLM_END else {"a": 1}
    source = record(kind, component=component, name="op", parent_run_id=PARENT_ID, data=data)
    event = normalize_callback_event(source, run_id=RUN_ID)

    assert (event.run_id, event.sequence, event.timestamp) == (RUN_ID, 0, STAMP)
    assert event.event_type == event_type
    assert event.step_id == derive_step_id(RUN_ID, SOURCE_ID)
    assert event.payload["source"] == {
        "framework": "langchain",
        "kind": kind.value,
        "execution_id": str(SOURCE_ID),
        "parent_execution_id": str(PARENT_ID),
        "event_id": None,
    }
    assert event.payload["parent_step_id"] == str(derive_step_id(RUN_ID, PARENT_ID))
    assert event.payload["name"] == "op"
    assert event.payload.get("step_kind") == step_kind
    assert ("step_kind" in event.payload) == (event_type != EventType.CUSTOM)
    content = {"input", "output", "error", "retry", "data"} & set(event.payload)
    assert content == {content_key}
    assert "malformed" not in event.payload


def test_every_kind_is_start_terminal_or_neither() -> None:
    starts = {kind for kind in K if kind.is_start}
    terminals = {kind for kind in K if kind.is_terminal}
    assert starts == {K.CHAIN_START, K.LLM_START, K.TOOL_START, K.RETRIEVER_START}
    assert len(terminals) == 8 and not starts & terminals
    assert {kind for kind in K if kind.is_error} < terminals


def test_step_id_is_stable_and_scoped_to_the_run() -> None:
    assert derive_step_id(RUN_ID, SOURCE_ID) == uuid5(RUN_ID, str(SOURCE_ID))
    assert derive_step_id(RUN_ID, SOURCE_ID) != derive_step_id(uuid4(), SOURCE_ID)


def test_root_operation_has_no_parent_and_keeps_none_content() -> None:
    result = payload(K.CHAIN_END)
    assert result["parent_step_id"] is None
    assert result["source"]["parent_execution_id"] is None
    assert result["name"] is None
    assert result["output"] is None


class HostileZone(tzinfo):
    def utcoffset(self, value: datetime | None) -> Any:
        raise RuntimeError


@pytest.mark.parametrize(
    ("event", "run_id"),
    [
        ({"kind": "chain_start"}, RUN_ID),
        (None, RUN_ID),
        (record(), str(RUN_ID)),
        (record(), None),
        (record("chain_start"), RUN_ID),
        (record(run_id=str(SOURCE_ID)), RUN_ID),
        (record(timestamp=datetime(2026, 1, 1)), RUN_ID),
        (record(timestamp=datetime(2026, 1, 1, tzinfo=HostileZone())), RUN_ID),
        (record(timestamp="now"), RUN_ID),
    ],
    ids=str,
)
def test_invalid_identity_raises(event: Any, run_id: Any) -> None:
    with pytest.raises(LangChainNormalizationError) as error:
        normalize_callback_event(event, run_id=run_id)
    assert isinstance(error.value, AdapterError)


def test_malformed_optional_fields_are_named_and_not_raised() -> None:
    result = payload(
        K.LLM_START,
        parent_run_id="parent",
        name=5,
        component=Component.TOOL,
        tags="tag",
        metadata=["x"],
        extra={"invocation_params": "p", "tool_call_id": 1},
        data=["prompt"],
    )
    assert result["malformed"] == [
        "parent_run_id",
        "name",
        "component",
        "tags",
        "metadata",
        "invocation_params",
        "tool_call_id",
    ]
    assert result["name"] is result["parent_step_id"] is result["step_kind"] is None
    assert result["source"]["parent_execution_id"] is None
    assert result["input"] == ["prompt"]
    assert not {"tags", "metadata", "model", "tool_call_id"} & set(result)


def test_malformed_extra_and_partial_tags() -> None:
    result = payload(K.CHAIN_START, tags=["ok", 3], extra=7, metadata={"k": object()})
    assert result["malformed"] == ["tags", "extra"]
    assert result["tags"] == ["ok"]
    assert result["metadata"]["k"]["__unserializable__"] is True


def test_empty_context_is_omitted() -> None:
    assert not {"tags", "metadata", "malformed"} & set(payload(K.CHAIN_START, tags=[], metadata={}))


def test_model_uses_metadata_then_allowed_parameters_only() -> None:
    result = payload(
        K.LLM_START,
        component=Component.CHAT_MODEL,
        metadata={"ls_provider": "openai", "ls_model_name": "m-1", "ls_temperature": 0.5},
        extra={
            "invocation_params": {
                "model": "other",
                "temperature": 0.9,
                "max_tokens": 10,
                "top_p": {"api_key": SECRET},
                "api_key": SECRET,
                "extra_headers": {"Authorization": SECRET},
            },
            "unknown": SECRET,
        },
    )
    assert result["model"] == {
        "provider": "openai",
        "name": "m-1",
        "temperature": 0.5,
        "max_tokens": 10,
    }
    assert SECRET not in json.dumps(result)


def test_chat_result_keeps_messages_and_message_usage() -> None:
    usage = {
        "input_tokens": 3,
        "output_tokens": 4,
        "total_tokens": 7,
        "input_token_details": {"cache_read": 1, "note": "x"},
    }
    result = payload(
        K.LLM_END,
        data=llm_result(
            chat(usage_metadata=usage),
            chat(usage_metadata=usage),
            llm_output={"token_usage": {"total_tokens": 99}},
        ),
    )
    ((first, second),) = result["output"]["generations"]
    assert first == second and first["content"] == "hi"
    assert result["usage"] == usage | {"input_token_details": {"cache_read": 1}}


def test_text_result_falls_back_to_llm_output_usage() -> None:
    generation = SimpleNamespace(text="done", generation_info={"finish_reason": "stop"})
    token_usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": True}
    result = payload(
        K.LLM_END, data=llm_result(generation, llm_output={"token_usage": token_usage})
    )
    assert result["output"] == {
        "generations": [[{"text": "done", "generation_info": {"finish_reason": "stop"}}]]
    }
    assert result["usage"] == {"input_tokens": 1, "output_tokens": 2}


@pytest.mark.parametrize(
    "data",
    [
        None,
        "text",
        SimpleNamespace(generations="x"),
        SimpleNamespace(generations=[1]),
        llm_result(object()),
    ],
)
def test_malformed_llm_output_is_marked(data: Any) -> None:
    result = payload(K.LLM_END, data=data)
    assert result["malformed"] == ["output"]
    assert "usage" not in result


def test_malformed_usage_is_marked() -> None:
    result = payload(K.LLM_END, data=llm_result(chat(usage_metadata="many")))
    assert result["malformed"] == ["usage"]


@pytest.mark.parametrize(
    ("output", "failed"),
    [
        (Message(type="tool", status="error", content="no", tool_call_id="c1"), True),
        (Message(type="tool", status="success", content="ok", tool_call_id="c1"), False),
        (Message(type="job", status="error", tool_call_id="c1"), False),
    ],
)
def test_tool_message_status(output: Any, failed: bool) -> None:
    event = normalize_callback_event(record(K.TOOL_END, data=output), run_id=RUN_ID)
    assert event.event_type == (EventType.TOOL_FAILED if failed else EventType.TOOL_COMPLETED)
    assert event.payload.get("handled", False) is failed
    assert event.payload["tool_call_id"] == "c1"
    assert event.payload["output"]["status"] == output.status


class SilentError(Exception):
    def __str__(self) -> str:
        raise RuntimeError


@pytest.mark.parametrize(
    ("error", "expected", "malformed"),
    [
        (ValueError("bad\ud800"), {"type": "ValueError", "message": "bad\\ud800"}, None),
        (KeyboardInterrupt(), {"type": "KeyboardInterrupt", "message": ""}, None),
        (
            SilentError(),
            {
                "type": "SilentError",
                "message": {"__unserializable__": True, "type": "SilentError"},
            },
            None,
        ),
        ("oops", {"type": "str"}, ["error"]),
    ],
    ids=["surrogate", "base-exception", "silent", "not-an-exception"],
)
def test_error(error: Any, expected: Any, malformed: Any) -> None:
    result = payload(K.TOOL_ERROR, data=error, extra={"tool_call_id": "c1"})
    assert result["error"] == expected
    assert result.get("malformed") == malformed
    assert result["tool_call_id"] == "c1"


def retry_state(error: Exception) -> SimpleNamespace:
    outcome = SimpleNamespace(exception=lambda timeout=None: error)
    return SimpleNamespace(attempt_number=2, outcome=outcome, args=(SECRET,))


def test_retry_records_attempt_and_error() -> None:
    assert payload(K.RETRY, data=retry_state(ValueError("x")))["retry"] == {
        "attempt": 2,
        "error": {"type": "ValueError", "message": "x"},
    }
    assert payload(K.RETRY, data=object())["retry"] == {"attempt": None}


@pytest.mark.parametrize("kind", list(K))
def test_capture_io_false_omits_all_content(kind: CallbackKind) -> None:
    text = SimpleNamespace(text=SECRET)
    data: Any = {
        K.LLM_END: llm_result(chat(reply=SECRET, usage_metadata={"input_tokens": 1}), text),
        K.TOOL_END: Message(type="tool", status="error", content=SECRET, tool_call_id="c"),
        K.RETRY: retry_state(ValueError(SECRET)),
    }.get(kind, ValueError(SECRET) if kind.is_error else {SECRET: SECRET})
    result = payload(kind, capture_io=False, data=data, metadata={"kept": 1})

    assert SECRET not in json.dumps(result)
    assert not {"input", "output", "data"} & set(result)
    assert result["metadata"] == {"kept": 1}
    if kind is K.LLM_END:
        assert result["usage"] == {"input_tokens": 1}
    if kind.is_error:
        assert result["error"] == {"type": "ValueError"}


class Hostile:
    __hash__ = None  # type: ignore[assignment]

    def __getattribute__(self, name: str) -> Any:
        raise RuntimeError(name)

    def __bool__(self) -> bool:
        raise RuntimeError("bool")

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("eq")


@pytest.mark.parametrize("kind", list(K))
def test_hostile_fields_never_raise(kind: CallbackKind) -> None:
    bad = Hostile()
    fields = ("parent_run_id", "name", "component", "tags", "metadata", "extra", "data")
    assert "parent_run_id" in payload(kind, **dict.fromkeys(fields, bad))["malformed"]
    generation = SimpleNamespace(text="t", generation_info=bad)
    payload(kind, data=llm_result(generation, bad, llm_output=bad), extra={"tool_call_id": bad})


def test_record_repr_omits_content() -> None:
    event = record(data=SECRET, metadata={"a": SECRET}, extra={"api_key": SECRET})
    assert SECRET not in repr(event)


def test_normalization_does_not_import_langchain() -> None:
    script = (
        "import sys, agentguard.integrations.langchain.normalizer\n"
        "print([m for m in sys.modules if m.split('.')[0].startswith('langchain')])"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


@pytest.mark.parametrize(
    "key",
    ["api_key", "OPENAI_API_KEY", "apiKey", "password", "client_secret", "Authorization"]
    + ["access_token", "accessToken", "token", "aws_credentials", "private-key"]
    + ["aws_access_key_id", "accessKey", "githubToken", "github_token", "pwd", "jwt", "cookie"],
)
def test_credentials_in_metadata_are_redacted(key) -> None:
    event = LangChainCallbackEvent(
        kind=CallbackKind.CHAIN_START,
        run_id=uuid4(),
        timestamp=datetime.now(timezone.utc),
        metadata={key: "s3cret", "nested": [{key: {"value": "s3cret"}}], "tenant": "a"},
    )
    metadata = normalize_callback_event(event, run_id=uuid4()).payload["metadata"]
    assert metadata == {key: "[redacted]", "nested": [{key: "[redacted]"}], "tenant": "a"}


@pytest.mark.parametrize(
    "key", ["ls_max_tokens", "maxTokens", "tokenizer", "total_tokens", "thread_id", "author"]
)
def test_ordinary_metadata_is_not_redacted(key) -> None:
    event = LangChainCallbackEvent(
        kind=CallbackKind.CHAIN_START,
        run_id=uuid4(),
        timestamp=datetime.now(timezone.utc),
        metadata={key: 1},
    )
    assert normalize_callback_event(event, run_id=uuid4()).payload["metadata"] == {key: 1}


@pytest.mark.parametrize(
    ("costs", "cached"), [([0], True), ([0, 0], True), ([0.1], False), ([None], False), ([], False)]
)
def test_cached_answers_are_marked(costs: list[Any], cached: bool) -> None:
    usage = {"input_tokens": 1, "output_tokens": 1}
    messages = [
        chat(usage_metadata=usage if cost is None else {**usage, "total_cost": cost})
        for cost in costs
    ]
    result = payload(K.LLM_END, data=llm_result(*messages))
    assert result.get("cached", False) is cached
    assert "total_cost" not in result.get("usage", {})


def test_control_flow_of_langgraph_is_marked() -> None:
    errors = pytest.importorskip("langgraph.errors")
    assert payload(K.CHAIN_ERROR, data=errors.GraphInterrupt(()))["control_flow"] is True
    assert "control_flow" not in payload(K.CHAIN_ERROR, data=errors.GraphRecursionError("x"))
    assert "control_flow" not in payload(K.CHAIN_ERROR, data=ValueError("x"))
