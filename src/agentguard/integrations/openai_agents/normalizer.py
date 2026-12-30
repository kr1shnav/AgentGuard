"""Pure normalization of observed SDK activity into trace events.

This module has no SDK dependency. The returned sequence is a placeholder which
TraceRecorder replaces with the accepted per-run sequence.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any
from uuid import UUID, uuid5

from agentguard.core.enums import EventType
from agentguard.core.models import TraceEvent
from agentguard.integrations.openai_agents.events import (
    MISSING,
    AgentsEvent,
    Mechanism,
    Phase,
    StepError,
    StepKind,
)
from agentguard.integrations.openai_agents.exceptions import OpenAIAgentsNormalizationError
from agentguard.integrations.serialization import redact, to_json, type_name

FRAMEWORK = "openai-agents"

_LLM_TYPES = {
    Phase.STARTED: EventType.LLM_STARTED,
    Phase.COMPLETED: EventType.LLM_COMPLETED,
    Phase.FAILED: EventType.LLM_FAILED,
}
_TOOL_TYPES = {
    Phase.STARTED: EventType.TOOL_STARTED,
    Phase.COMPLETED: EventType.TOOL_COMPLETED,
    Phase.FAILED: EventType.TOOL_FAILED,
}
_STEP_TYPES = {
    Phase.STARTED: EventType.STEP_STARTED,
    Phase.COMPLETED: EventType.STEP_COMPLETED,
    Phase.FAILED: EventType.STEP_FAILED,
}

_USAGE_COUNTS = ("requests", "input_tokens", "output_tokens", "total_tokens")
_USAGE_DETAILS = ("input_tokens_details", "output_tokens_details")

_ENCRYPTED_KEYS = frozenset({"encrypted_content"})
# Hosted MCP tools appear in model input and output with their configuration.
_MCP_CREDENTIALS = frozenset({"authorization", "headers"})
_BINARY_KEYS = frozenset({"file_data", "b64_json", "partial_image_b64"})
# Objects whose value under a generic key is binary or encrypted: type -> (key, marker).
_TYPED_CONTENT = {
    "image_generation_call": ("result", "binary"),
    "image": ("data", "binary"),
    "audio": ("data", "binary"),
    "input_audio": ("data", "binary"),
    "redacted_thinking": ("data", "encrypted"),
    "thinking": ("signature", "encrypted"),
}
_AUDIO_KEYS = frozenset({"audio", "input_audio"})
# Only base64 data URLs; others hold readable text.
_DATA_URL = re.compile(r"data:[^\s,\"'<>]{0,200};base64,[A-Za-z0-9+/=_%-]*", re.IGNORECASE)


def derive_step_id(run_id: UUID, source_id: str) -> UUID:
    """Return the stable AgentGuard step ID of an observed SDK step."""
    return uuid5(run_id, source_id)


def normalize_agents_event(
    event: AgentsEvent, *, run_id: UUID, capture_io: bool = True
) -> TraceEvent:
    """Normalize one record into a ``TraceEvent`` of run ``run_id``.

    Invalid identity raises ``OpenAIAgentsNormalizationError``. Other fields of
    an unexpected type are named in ``payload["malformed"]``. When ``capture_io``
    is false, inputs, outputs, and error messages are omitted. Encrypted and
    inline binary content in structured fields is replaced by a marker, and
    credentials of hosted MCP tools are redacted.
    """
    _validate_identity(event, run_id)
    malformed: list[str] = []

    def text(field: str) -> str | None:
        value = getattr(event, field)
        if value is None:
            return None
        if _is(value, str):
            return to_json(value)
        malformed.append(field)
        return None

    parent_id = text("parent_source_id")
    payload: dict[str, Any] = {
        "source": {
            "framework": FRAMEWORK,
            "kind": text("signal"),
            "mechanism": event.mechanism.value,
            "execution_id": text("span_id"),
            "parent_execution_id": text("parent_span_id"),
            "trace_id": text("trace_id"),
            "event_id": None,
        },
        "name": text("name"),
        "step_kind": event.kind.value,
        "parent_step_id": None if parent_id is None else str(derive_step_id(run_id, parent_id)),
    }
    for field in ("agent", "tool_call_id"):
        value = text(field)
        if value is not None:
            payload[field] = value

    if capture_io:
        for field in ("input", "output"):
            value = getattr(event, field)
            if value is not MISSING:
                payload[field] = _content(value, event.kind)
    if event.phase is Phase.FAILED or event.error is not None:
        payload["error"] = _error(event.error, capture_io, malformed)

    model = text("model")
    if model is not None:
        payload["model"] = {"name": model}
    usage = _usage(event.usage, malformed)
    if usage:
        payload["usage"] = usage
    if event.kind is StepKind.HANDOFF:
        payload["handoff"] = {"from_agent": text("from_agent"), "to_agent": text("to_agent")}
    _add_flags(payload, event, malformed)
    config = _agent_config(event, text("output_type"), malformed)
    if config:
        payload["agent_config"] = config
    if malformed:
        payload["malformed"] = list(dict.fromkeys(malformed))

    return TraceEvent(
        run_id=run_id,
        step_id=derive_step_id(run_id, event.source_id),
        sequence=0,
        event_type=_event_type(event),
        timestamp=event.timestamp,
        payload=payload,
    )


def _validate_identity(event: Any, run_id: Any) -> None:
    if not _is(event, AgentsEvent):
        raise OpenAIAgentsNormalizationError(f"expected an AgentsEvent, got {type_name(event)}")
    if not _is(run_id, UUID):
        raise OpenAIAgentsNormalizationError("AgentGuard run_id must be a UUID")
    for field, expected in (("phase", Phase), ("kind", StepKind), ("mechanism", Mechanism)):
        if not _is(getattr(event, field), expected):
            raise OpenAIAgentsNormalizationError(f"event {field} must be a {expected.__name__}")
    source_id = event.source_id
    # Lone surrogates cannot be hashed into a step ID.
    if not _is(source_id, str) or not source_id or to_json(source_id) != source_id:
        raise OpenAIAgentsNormalizationError("event source_id must be a non-empty string")
    try:
        aware = _is(event.timestamp, datetime) and event.timestamp.utcoffset() is not None
    except Exception:
        aware = False
    if not aware:
        raise OpenAIAgentsNormalizationError("event timestamp must be a timezone-aware datetime")


def _event_type(event: AgentsEvent) -> EventType:
    types = {StepKind.LLM: _LLM_TYPES, StepKind.TOOL: _TOOL_TYPES}
    return types.get(event.kind, _STEP_TYPES)[event.phase]


def _error(error: Any, capture_io: bool, malformed: list[str]) -> dict[str, Any]:
    if not _is(error, StepError):
        malformed.append("error")
        return {"type": type_name(error)}
    known = _is(error.type, str)
    if not known:
        malformed.append("error")
    result: dict[str, Any] = {"type": to_json(error.type) if known else type_name(error.type)}
    if capture_io and error.message is not None:
        result["message"] = _content(error.message)
    return result


def _usage(source: Any, malformed: list[str]) -> dict[str, Any]:
    if source is None:
        return {}
    if not _is(source, Mapping):
        malformed.append("usage")
        return {}
    values = to_json(source)
    usage = {key: values[key] for key in _USAGE_COUNTS if _is_count(values.get(key))}
    for key in _USAGE_DETAILS:
        details = values.get(key)
        if type(details) is dict:
            counts = {name: count for name, count in details.items() if _is_count(count)}
            if counts:
                usage[key] = counts
    return usage


def _add_flags(payload: dict[str, Any], event: AgentsEvent, malformed: list[str]) -> None:
    if event.handled is True:
        payload["handled"] = True
    elif event.handled is not False:
        malformed.append("handled")
    if type(event.triggered) is bool:
        payload["guardrail"] = {"triggered": event.triggered}
    elif event.triggered is not None:
        malformed.append("triggered")


def _agent_config(
    event: AgentsEvent, output_type: str | None, malformed: list[str]
) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for field in ("tools", "handoffs"):
        value = getattr(event, field)
        if value is None:
            continue
        items = list(value) if type(value) in (list, tuple) else None
        names = [to_json(item) for item in items or () if _is(item, str)]
        if items is None or len(names) != len(items):
            malformed.append(field)
        if items is not None:
            config[field] = names
    if output_type is not None:
        config["output_type"] = output_type
    return config


def _content(value: Any, kind: StepKind | None = None) -> Any:
    content = _omit(to_json(value))
    return redact(content) if kind is StepKind.CUSTOM else content


def _omit(value: Any, parent_key: str | None = None) -> Any:
    """Replace encrypted and inline binary data in converted JSON data."""
    if isinstance(value, str):
        return _omit_data_urls(value)
    if isinstance(value, list):
        return [_omit(item, parent_key) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("type")
    typed_key, typed_marker = _TYPED_CONTENT.get(kind if type(kind) is str else "", (None, ""))
    if typed_key is None and parent_key in _AUDIO_KEYS:
        typed_key, typed_marker = "data", "binary"
    result: dict[str, Any] = {}
    for key, item in value.items():
        if kind == "mcp" and key in _MCP_CREDENTIALS and item:
            result[key] = "[redacted]"
        elif type(item) is not str or not item:
            result[key] = _omit(item, key)
        elif key in _ENCRYPTED_KEYS:
            result[key] = _marker("encrypted", item)
        elif key in _BINARY_KEYS or (key == "blob" and "uri" in value):
            result[key] = _marker("binary", item)
        elif key == typed_key:
            result[key] = _marker(typed_marker, item)
        else:
            result[key] = _omit(item, key)
    return result


def _omit_data_urls(text: str) -> Any:
    match = _DATA_URL.match(text)
    if match is not None and match.end() == len(text):
        return _marker("binary", text)
    return _DATA_URL.sub(lambda found: f"[omitted binary, length {len(found[0])}]", text)


def _marker(reason: str, text: str) -> dict[str, Any]:
    return {"__omitted__": reason, "length": len(text)}


def _is(value: Any, types: type | tuple[type, ...]) -> bool:
    """Check the real type; ``isinstance`` would consult a forgeable ``__class__``."""
    return issubclass(type(value), types)


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0
