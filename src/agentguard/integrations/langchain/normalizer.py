"""Pure normalization of LangChain callback records into trace events.

This module has no LangChain dependency; model results and messages are read
by their documented attributes. The returned sequence is a placeholder which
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
from agentguard.integrations.langchain.events import (
    CallbackKind,
    Component,
    LangChainCallbackEvent,
)
from agentguard.integrations.langchain.exceptions import LangChainNormalizationError
from agentguard.integrations.langchain.serialization import to_json, type_name, unserializable

FRAMEWORK = "langchain"

_LLM_COMPONENTS = frozenset({Component.LLM, Component.CHAT_MODEL})

# Kinds absent from this mapping are recorded as custom events.
_OPERATIONS: dict[CallbackKind, tuple[EventType, frozenset[Component]]] = {
    CallbackKind.CHAIN_START: (EventType.STEP_STARTED, frozenset({Component.CHAIN})),
    CallbackKind.CHAIN_END: (EventType.STEP_COMPLETED, frozenset({Component.CHAIN})),
    CallbackKind.CHAIN_ERROR: (EventType.STEP_FAILED, frozenset({Component.CHAIN})),
    CallbackKind.RETRIEVER_START: (EventType.STEP_STARTED, frozenset({Component.RETRIEVER})),
    CallbackKind.RETRIEVER_END: (EventType.STEP_COMPLETED, frozenset({Component.RETRIEVER})),
    CallbackKind.RETRIEVER_ERROR: (EventType.STEP_FAILED, frozenset({Component.RETRIEVER})),
    CallbackKind.LLM_START: (EventType.LLM_STARTED, _LLM_COMPONENTS),
    CallbackKind.LLM_END: (EventType.LLM_COMPLETED, _LLM_COMPONENTS),
    CallbackKind.LLM_ERROR: (EventType.LLM_FAILED, _LLM_COMPONENTS),
    CallbackKind.TOOL_START: (EventType.TOOL_STARTED, frozenset({Component.TOOL})),
    CallbackKind.TOOL_END: (EventType.TOOL_COMPLETED, frozenset({Component.TOOL})),
    CallbackKind.TOOL_ERROR: (EventType.TOOL_FAILED, frozenset({Component.TOOL})),
}

# Model description: payload key -> metadata key, preferred over parameters.
_MODEL_METADATA = {
    "provider": "ls_provider",
    "name": "ls_model_name",
    "type": "ls_model_type",
    "temperature": "ls_temperature",
    "max_tokens": "ls_max_tokens",
}
# Invocation parameter -> payload key. Anything else may be a credential.
_MODEL_PARAMETERS = {
    "model": "name",
    "model_name": "name",
    "temperature": "temperature",
    "max_tokens": "max_tokens",
    "max_completion_tokens": "max_tokens",
    "top_p": "top_p",
    "top_k": "top_k",
    "n": "n",
    "seed": "seed",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
}
# Metadata is retained even without capture_io, and frameworks copy configuration
# values such as ``configurable["api_key"]`` into it.
_CREDENTIAL_KEY = re.compile(
    r"(?i:(api|access|private|signing|encryption)[-_ ]?key|secret|passw(or)?d|passphrase"
    r"|authorization|credential|bearer|cookie|connection[-_ ]?string"
    r"|(^|[-_ ])(token|pwd|jwt|auth)$)|[a-z]Token$"
)
_REDACTED = "[redacted]"
_USAGE_COUNTS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "prompt_tokens": "input_tokens",
    "completion_tokens": "output_tokens",
    "total_tokens": "total_tokens",
}
_USAGE_DETAILS = ("input_token_details", "output_token_details")


def derive_step_id(run_id: UUID, source_run_id: UUID) -> UUID:
    """Return the stable AgentGuard step ID of a LangChain operation."""
    return uuid5(run_id, str(source_run_id))


def normalize_callback_event(
    event: LangChainCallbackEvent,
    *,
    run_id: UUID,
    capture_io: bool = True,
    parent_observed: bool = True,
) -> TraceEvent:
    """Normalize one callback record into a ``TraceEvent`` of run ``run_id``.

    Invalid identity raises ``LangChainNormalizationError``. Other fields of an
    unexpected type are named in ``payload["malformed"]``. When ``capture_io``
    is false, inputs, outputs, custom data, and error messages are omitted.
    Metadata values under credential-like keys are always redacted.
    When ``parent_observed`` is false, the parent belongs to no step of this
    run and is retained only as ``source.parent_execution_id``.
    """
    _validate_identity(event, run_id)
    malformed: list[str] = []
    kind = event.kind

    parent_id = event.parent_run_id
    if parent_id is not None and not _is(parent_id, UUID):
        malformed.append("parent_run_id")
        parent_id = None

    payload: dict[str, Any] = {
        "source": {
            "framework": FRAMEWORK,
            "kind": kind.value,
            "execution_id": str(event.run_id),
            "parent_execution_id": None if parent_id is None else str(parent_id),
            "event_id": None,
        },
        "name": _string(event.name, "name", malformed),
        "parent_step_id": (
            str(derive_step_id(run_id, parent_id))
            if parent_id is not None and parent_observed
            else None
        ),
    }
    event_type = EventType.CUSTOM
    operation = _OPERATIONS.get(kind)
    if operation is not None:
        event_type, components = operation
        payload["step_kind"] = _step_kind(event.component, components, malformed)
    _add_context(payload, event, malformed)

    if kind.is_error:
        payload["error"] = describe_error(event.data, capture_io, malformed)
    elif kind is CallbackKind.LLM_END:
        output = _llm_output(payload, event.data, malformed)
        if capture_io:
            payload["output"] = to_json(output)
    elif kind is CallbackKind.RETRY:
        payload["retry"] = _retry(event.data, capture_io)
    elif capture_io:
        key = "input" if kind.is_start else "output" if kind.is_terminal else "data"
        payload[key] = to_json(event.data)

    if capture_io and kind in (CallbackKind.CHAIN_END, CallbackKind.CHAIN_ERROR):
        inputs = _get(event.extra, "inputs")
        if inputs is not None:
            payload["input"] = to_json(inputs)

    if kind is CallbackKind.TOOL_END and _is_error_message(event.data):
        event_type = EventType.TOOL_FAILED
        payload["handled"] = True
    if malformed:
        payload["malformed"] = list(dict.fromkeys(malformed))

    return TraceEvent(
        run_id=run_id,
        step_id=derive_step_id(run_id, event.run_id),
        sequence=0,
        event_type=event_type,
        timestamp=event.timestamp,
        payload=payload,
    )


def _validate_identity(event: Any, run_id: Any) -> None:
    if not _is(event, LangChainCallbackEvent):
        raise LangChainNormalizationError(
            f"expected a LangChainCallbackEvent, got {type_name(event)}"
        )
    if not _is(run_id, UUID):
        raise LangChainNormalizationError("AgentGuard run_id must be a UUID")
    if not _is(event.kind, CallbackKind):
        raise LangChainNormalizationError("callback kind must be a CallbackKind")
    if not _is(event.run_id, UUID):
        raise LangChainNormalizationError(f"{event.kind} callback run_id must be a UUID")
    try:
        aware = _is(event.timestamp, datetime) and event.timestamp.utcoffset() is not None
    except Exception:
        aware = False
    if not aware:
        raise LangChainNormalizationError(
            f"{event.kind} callback timestamp must be a timezone-aware datetime"
        )


def _step_kind(component: Any, allowed: frozenset[Component], malformed: list[str]) -> str | None:
    if _is(component, Component) and component in allowed:
        return component.value
    if component is not None:
        malformed.append("component")
    # A completion or text model cannot be told apart without the component.
    return next(iter(allowed)).value if len(allowed) == 1 else None


def _add_context(
    payload: dict[str, Any], event: LangChainCallbackEvent, malformed: list[str]
) -> None:
    """Add tags, metadata, model description, and tool call ID when present."""
    if event.tags is not None:
        tags = _items(event.tags)
        valid = [to_json(tag) for tag in tags or () if _is(tag, str)]
        if tags is None or len(valid) != len(tags):
            malformed.append("tags")
        if valid:
            payload["tags"] = valid

    metadata = _mapping(event.metadata, "metadata", malformed)
    if metadata is not None:
        converted = _redact(to_json(metadata))
        if converted:
            payload["metadata"] = converted

    extra = _mapping(event.extra, "extra", malformed)
    parameters = _mapping(_get(extra, "invocation_params"), "invocation_params", malformed)
    if event.kind in (CallbackKind.LLM_START, CallbackKind.LLM_END, CallbackKind.LLM_ERROR):
        model = _model(metadata, parameters)
        if model:
            payload["model"] = model

    call_id = _string(_get(extra, "tool_call_id"), "tool_call_id", malformed)
    if call_id is None and event.kind is CallbackKind.TOOL_END:
        output_id = _attribute(event.data, "tool_call_id")
        call_id = to_json(output_id) if _is(output_id, str) else None
    if call_id is not None:
        payload["tool_call_id"] = call_id


def _redact(value: Any) -> Any:
    """Replace values stored under credential-like keys in converted JSON data."""
    if isinstance(value, dict):
        return {
            key: _REDACTED if _CREDENTIAL_KEY.search(key) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _model(metadata: Any, parameters: Any) -> dict[str, Any]:
    model: dict[str, Any] = {}
    candidates = [(key, _get(metadata, source)) for key, source in _MODEL_METADATA.items()]
    candidates += [(key, _get(parameters, source)) for source, key in _MODEL_PARAMETERS.items()]
    for key, value in candidates:
        if key not in model and _is(value, (str, int, float)):
            model[key] = to_json(value)
    return model


def _llm_output(payload: dict[str, Any], result: Any, malformed: list[str]) -> Any:
    """Add token usage to ``payload`` and return the content of a model result."""
    batches = _items(_attribute(result, "generations"))
    groups = [_items(batch) for batch in batches or ()]
    if batches is None or any(group is None for group in groups):
        malformed.append("output")
        return result

    messages = []
    content: list[list[Any]] = []
    for group in groups:
        content.append([])
        for generation in group or ():
            message = _attribute(generation, "message")
            if message is not None:
                messages.append(message)
                content[-1].append(message)
                continue
            text = _attribute(generation, "text")
            if not _is(text, str):
                malformed.append("output")
                content[-1].append(generation)
                continue
            item = {"text": text}
            info = _attribute(generation, "generation_info")
            if info is not None:
                item["generation_info"] = info
            content[-1].append(item)

    # Alternative generations repeat the usage of their shared request, so the
    # first value is used instead of a sum.
    sources = [_attribute(message, "usage_metadata") for message in messages]
    sources.append(_get(_attribute(result, "llm_output"), "token_usage"))
    for source in sources:
        usage = _usage(_mapping(source, "usage", malformed))
        if usage:
            payload["usage"] = usage
            break
    return {"generations": content}


def _usage(source: Any) -> dict[str, Any]:
    usage: dict[str, Any] = {}
    for name, key in _USAGE_COUNTS.items():
        count = _get(source, name)
        if key not in usage and _is_count(count):
            usage[key] = to_json(count)
    for name in _USAGE_DETAILS:
        details = to_json(_get(source, name))
        if type(details) is dict and "__unserializable__" not in details:
            counts = {key: value for key, value in details.items() if _is_count(value)}
            if counts:
                usage[name] = counts
    return usage


def describe_error(error: Any, capture_io: bool, malformed: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"type": type_name(error)}
    if not _is(error, BaseException):
        malformed.append("error")
    elif capture_io:
        try:
            result["message"] = to_json(str(error))
        except Exception:
            result["message"] = unserializable(error)
    return result


def _retry(state: Any, capture_io: bool) -> dict[str, Any]:
    """Describe a tenacity ``RetryCallState`` by its public attributes."""
    attempt = _attribute(state, "attempt_number")
    result: dict[str, Any] = {"attempt": to_json(attempt) if _is_count(attempt) else None}
    try:
        error = state.outcome.exception(timeout=0)
    except Exception:
        error = None
    if _is(error, BaseException):
        result["error"] = describe_error(error, capture_io, [])
    return result


def _is_error_message(output: Any) -> bool:
    """Return whether a tool output is a ``ToolMessage`` reporting an error."""
    values = (_attribute(output, "type"), _attribute(output, "status"))
    return all(_is(value, str) for value in values) and to_json(values) == ["tool", "error"]


def _is(value: Any, types: type | tuple[type, ...]) -> bool:
    """Check the real type; ``isinstance`` would consult a forgeable ``__class__``."""
    return issubclass(type(value), types)


def _is_count(value: Any) -> bool:
    return _is(value, int) and not _is(value, bool) and int.__ge__(value, 0)


def _attribute(value: Any, name: str) -> Any:
    try:
        return getattr(value, name, None)
    except Exception:
        return None


def _get(mapping: Any, key: str) -> Any:
    try:
        return None if mapping is None else mapping.get(key)
    except Exception:
        return None


def _items(value: Any) -> list[Any] | None:
    """Return the items of a list or tuple, ignoring overrides in subclasses."""
    if _is(value, list):
        return list.copy(value)
    return list(tuple.__iter__(value)) if _is(value, tuple) else None


def _mapping(value: Any, field: str, malformed: list[str]) -> Any:
    if value is None or _is(value, Mapping):
        return value
    malformed.append(field)
    return None


def _string(value: Any, field: str, malformed: list[str]) -> str | None:
    if value is None:
        return None
    if _is(value, str):
        return to_json(value)
    malformed.append(field)
    return None
