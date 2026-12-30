import json
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid5

import pytest

from agentguard.core.enums import EventType
from agentguard.integrations.exceptions import AdapterError, ObservationError
from agentguard.integrations.openai_agents.events import (
    AgentsEvent,
    Mechanism,
    Phase,
    StepError,
    StepKind,
)
from agentguard.integrations.openai_agents.exceptions import (
    OpenAIAgentsNormalizationError,
    OpenAIAgentsObservationError,
)
from agentguard.integrations.openai_agents.normalizer import (
    derive_step_id,
    normalize_agents_event,
)

RUN_ID = UUID(int=1)
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)
SECRET = "sensitive-content"
STEP_TYPES = (EventType.STEP_STARTED, EventType.STEP_COMPLETED, EventType.STEP_FAILED)


def record(**fields: Any) -> AgentsEvent:
    defaults: dict[str, Any] = {
        "phase": Phase.COMPLETED,
        "kind": StepKind.TOOL,
        "source_id": "span_1",
        "timestamp": STAMP,
        "mechanism": Mechanism.SPAN,
    }
    return AgentsEvent(**{**defaults, **fields})


def payload(*, capture_io: bool = True, **fields: Any) -> dict[str, Any]:
    event = normalize_agents_event(record(**fields), run_id=RUN_ID, capture_io=capture_io)
    json.dumps(event.payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return event.payload


@pytest.mark.parametrize("kind", StepKind)
def test_event_types(kind: StepKind) -> None:
    expected = {
        StepKind.LLM: (EventType.LLM_STARTED, EventType.LLM_COMPLETED, EventType.LLM_FAILED),
        StepKind.TOOL: (EventType.TOOL_STARTED, EventType.TOOL_COMPLETED, EventType.TOOL_FAILED),
    }.get(kind, STEP_TYPES)
    for phase, event_type in zip(Phase, expected, strict=True):
        event = normalize_agents_event(
            record(kind=kind, phase=phase, error=StepError("E")), run_id=RUN_ID
        )
        assert event.event_type == event_type
        assert event.payload["step_kind"] == kind.value


def test_identity_and_source() -> None:
    event = normalize_agents_event(
        record(
            parent_source_id="span_0",
            span_id="span_1",
            parent_span_id="span_turn",
            trace_id="trace_1",
            signal="function",
            name="search",
        ),
        run_id=RUN_ID,
    )
    assert event.run_id == RUN_ID
    assert event.timestamp == STAMP
    assert event.step_id == derive_step_id(RUN_ID, "span_1") == uuid5(RUN_ID, "span_1")
    assert event.payload == {
        "source": {
            "framework": "openai-agents",
            "kind": "function",
            "mechanism": "span",
            "execution_id": "span_1",
            "parent_execution_id": "span_turn",
            "trace_id": "trace_1",
            "event_id": None,
        },
        "name": "search",
        "step_kind": "tool",
        "parent_step_id": str(derive_step_id(RUN_ID, "span_0")),
    }


def test_optional_fields() -> None:
    tool = payload(
        phase=Phase.FAILED,
        agent="helper",
        tool_call_id="call_1",
        handled=True,
        input='{"x":1}',
        output=None,
        error=StepError("ValueError", "boom"),
    )
    assert tool["agent"] == "helper"
    assert tool["tool_call_id"] == "call_1"
    assert tool["handled"] is True
    assert tool["input"] == '{"x":1}'
    assert tool["output"] is None
    assert tool["error"] == {"type": "ValueError", "message": "boom"}

    llm = payload(
        kind=StepKind.LLM,
        model="gpt",
        usage={
            "requests": 1,
            "input_tokens": 3,
            "output_tokens": True,
            "total_tokens": -1,
            "input_tokens_details": {"cached_tokens": 2, "note": SECRET},
            "other": SECRET,
        },
    )
    assert llm["model"] == {"name": "gpt"}
    assert llm["usage"] == {
        "requests": 1,
        "input_tokens": 3,
        "input_tokens_details": {"cached_tokens": 2},
    }

    handoff = payload(kind=StepKind.HANDOFF, from_agent="a")
    assert handoff["handoff"] == {"from_agent": "a", "to_agent": None}
    assert payload(kind=StepKind.GUARDRAIL, triggered=False)["guardrail"] == {"triggered": False}
    agent = payload(kind=StepKind.AGENT, tools=["t"], handoffs=(), output_type="str")
    assert agent["agent_config"] == {"tools": ["t"], "handoffs": [], "output_type": "str"}


def test_malformed_fields_are_named_and_omitted() -> None:
    result = payload(
        phase=Phase.FAILED,
        name=1,
        agent=b"a",
        parent_source_id=2,
        error=ValueError(SECRET),
        usage=[1],
        handled="yes",
        triggered="no",
        tools="abc",
        handoffs=["h", 3],
    )
    assert set(result["malformed"]) == {
        "name",
        "agent",
        "parent_source_id",
        "error",
        "usage",
        "handled",
        "triggered",
        "tools",
        "handoffs",
    }
    assert result["name"] is None
    assert result["parent_step_id"] is None
    assert result["error"] == {"type": "ValueError"}
    assert result["agent_config"] == {"handoffs": ["h"]}
    assert "handled" not in result and "guardrail" not in result


@pytest.mark.parametrize(
    "fields",
    [
        {"phase": "completed"},
        {"kind": "tool"},
        {"mechanism": "span"},
        {"source_id": ""},
        {"source_id": 1},
        {"source_id": "\ud800"},
        {"timestamp": datetime(2026, 1, 1)},
        {"timestamp": "2026"},
    ],
)
def test_invalid_identity_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(OpenAIAgentsNormalizationError):
        normalize_agents_event(record(**fields), run_id=RUN_ID)


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(OpenAIAgentsNormalizationError):
        normalize_agents_event(object(), run_id=RUN_ID)  # type: ignore[arg-type]
    with pytest.raises(OpenAIAgentsNormalizationError):
        normalize_agents_event(record(), run_id="run")  # type: ignore[arg-type]
    assert issubclass(OpenAIAgentsNormalizationError, AdapterError)
    assert issubclass(OpenAIAgentsObservationError, ObservationError)


@pytest.mark.parametrize(
    ("content", "path", "marker"),
    [
        ({"type": "reasoning", "encrypted_content": SECRET}, "encrypted_content", "encrypted"),
        ({"type": "thinking", "signature": SECRET}, "signature", "encrypted"),
        ({"type": "redacted_thinking", "data": SECRET}, "data", "encrypted"),
        ({"type": "input_file", "file_data": SECRET}, "file_data", "binary"),
        ({"type": "image_generation_call", "result": SECRET}, "result", "binary"),
        ({"type": "image", "data": SECRET}, "data", "binary"),
        ({"uri": "file://x", "blob": SECRET}, "blob", "binary"),
        ({"b64_json": SECRET}, "b64_json", "binary"),
    ],
)
@pytest.mark.parametrize("field", ["input", "output"])
def test_encrypted_and_binary_content_is_omitted(
    content: dict[str, Any], path: str, marker: str, field: str
) -> None:
    result = payload(kind=StepKind.LLM, **{field: [{"nested": content}]})
    assert SECRET not in json.dumps(result)
    omitted = result[field][0]["nested"][path]
    assert omitted == {"__omitted__": marker, "length": len(SECRET)}


def test_credentials_of_hosted_mcp_tools_are_redacted() -> None:
    tool = {
        "type": "mcp",
        "server_label": "docs",
        "authorization": SECRET,
        "headers": {"X-Key": SECRET},
    }
    content = [{"type": "tool_search_output", "tools": [tool]}]
    stored = payload(input=content, output=content)
    assert SECRET not in str(stored)
    for field in ("input", "output"):
        assert stored[field][0]["tools"][0] == {
            "type": "mcp",
            "server_label": "docs",
            "authorization": "[redacted]",
            "headers": "[redacted]",
        }


def test_audio_and_data_urls_are_omitted() -> None:
    url = "data:image/png;base64,AAAA"
    result = payload(
        input=[{"type": "input_audio", "input_audio": {"data": "BBBB", "format": "wav"}}, url],
        output={"image_url": {"url": url}, "text": f'see "{url}" and data: text'},
    )
    omitted = {"__omitted__": "binary", "length": len(url)}
    assert result["input"][0]["input_audio"] == {
        "data": {"__omitted__": "binary", "length": 4},
        "format": "wav",
    }
    assert result["input"][1] == omitted
    assert result["output"]["image_url"]["url"] == omitted
    assert result["output"]["text"] == (f'see "[omitted binary, length {len(url)}]" and data: text')


def test_ordinary_values_under_generic_keys_are_kept() -> None:
    content = {"type": "row", "data": "text", "result": "ok", "encrypted_content": None}
    assert payload(output=content)["output"] == content


def test_only_custom_data_is_redacted() -> None:
    data = {"api_key": SECRET, "step": 1}
    assert payload(kind=StepKind.CUSTOM, output=data)["output"] == {
        "api_key": "[redacted]",
        "step": 1,
    }
    assert payload(output=data)["output"] == data


@pytest.mark.parametrize("kind", StepKind)
@pytest.mark.parametrize("phase", Phase)
def test_capture_io_false_keeps_no_content(kind: StepKind, phase: Phase) -> None:
    result = payload(
        capture_io=False,
        kind=kind,
        phase=phase,
        input=SECRET,
        output={"x": SECRET},
        error=StepError("ValueError", SECRET),
    )
    assert SECRET not in json.dumps(result)
    assert result["error"] == {"type": "ValueError"}
    assert "input" not in result and "output" not in result


def test_repr_excludes_content() -> None:
    event = record(input=SECRET, output=SECRET, error=StepError("E", SECRET))
    assert SECRET not in repr(event)


def test_modules_do_not_import_the_sdk() -> None:
    code = (
        "import sys; import agentguard.integrations.openai_agents.normalizer; "
        "assert 'agents' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
