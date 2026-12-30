"""Pure-data normalization for documented LangGraph stream items.

This module intentionally has no LangGraph dependency and does not execute or
observe graphs. The returned sequence is a required, non-negative placeholder;
TraceRecorder replaces it with the accepted per-run sequence.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from agentguard.core.enums import EventType
from agentguard.core.models import TraceEvent
from agentguard.integrations.langgraph.exceptions import (
    LangGraphNormalizationError,
    UnsupportedStreamModeError,
)

SUPPORTED_STREAM_MODES = frozenset(
    {"values", "updates", "messages", "custom", "debug", "checkpoints", "tasks"}
)

FRAMEWORK = "langgraph"
INTERRUPT_KEY = "__interrupt__"
METADATA_KEY = "__metadata__"


def normalize_stream_item(
    mode: str,
    chunk: Any,
    *,
    run_id: UUID,
    timestamp: datetime | None = None,
) -> TraceEvent:
    """Normalize one documented LangGraph stream item into a ``TraceEvent``.

    ``updates`` and ``debug`` are completion/diagnostic observations, not
    inferred start events. ``messages`` accepts the documented
    ``(message_chunk, metadata)`` shape. A zero sequence is only a domain
    construction placeholder; this function never assigns trace order.
    """
    if mode not in SUPPORTED_STREAM_MODES:
        raise UnsupportedStreamModeError(f"unsupported LangGraph stream mode: {mode!r}")

    event_timestamp = timestamp or datetime.now(timezone.utc)
    if event_timestamp.tzinfo is None:
        raise LangGraphNormalizationError("timestamp must be timezone-aware")

    if mode == "updates":
        payload = {
            **_serializable_payload({"stream_mode": mode, "update": chunk}),
            **_node_description(chunk),
        }
        # An interrupted graph waits for input; no node has completed.
        interrupted = isinstance(chunk, Mapping) and set(chunk) == {INTERRUPT_KEY}
        event_type = EventType.CUSTOM if interrupted else EventType.STEP_COMPLETED
        return _event(run_id, event_type, event_timestamp, payload)

    if mode == "messages":
        if not isinstance(chunk, Sequence) or isinstance(chunk, (str, bytes)) or len(chunk) != 2:
            raise LangGraphNormalizationError(
                "messages stream item must be a (message_chunk, metadata) pair"
            )
        message, metadata = chunk
        if not isinstance(metadata, Mapping):
            raise LangGraphNormalizationError("messages metadata must be a mapping")
        payload = _serializable_payload(
            {"stream_mode": mode, "message": message, "metadata": metadata}
        )
        return _event(run_id, EventType.AGENT_MESSAGE, event_timestamp, payload)

    event_type = EventType.CUSTOM
    payload_key = mode
    payload = _serializable_payload({"stream_mode": mode, payload_key: chunk})
    return _event(run_id, event_type, event_timestamp, payload)


def _node_description(chunk: Any) -> dict[str, Any]:
    """Name the node which produced an update, if exactly one did."""
    description: dict[str, Any] = {"source": {"framework": FRAMEWORK}}
    if not isinstance(chunk, Mapping):
        return description
    nodes = [key for key in chunk if key not in (INTERRUPT_KEY, METADATA_KEY)]
    if len(nodes) == 1:
        description.update(name=str(nodes[0]), step_kind="node")
    metadata = chunk.get(METADATA_KEY)
    if isinstance(metadata, Mapping) and metadata.get("cached") is True:
        description["cached"] = True
    return description


def normalize_multi_mode_item(
    item: Any,
    *,
    run_id: UUID,
    timestamp: datetime | None = None,
) -> TraceEvent:
    """Normalize the documented ``(mode, chunk)`` multi-mode shape."""
    if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
        raise LangGraphNormalizationError("multi-mode item must be a (mode, chunk) pair")
    mode, chunk = item
    if not isinstance(mode, str):
        raise LangGraphNormalizationError("stream mode must be a string")
    return normalize_stream_item(mode, chunk, run_id=run_id, timestamp=timestamp)


def _event(
    run_id: UUID,
    event_type: EventType,
    timestamp: datetime,
    payload: dict[str, Any],
) -> TraceEvent:
    return TraceEvent(
        run_id=run_id,
        sequence=0,
        event_type=event_type,
        timestamp=timestamp,
        payload=payload,
    )


def _serializable_payload(value: Any) -> dict[str, Any]:
    try:
        converted = _to_json_value(value)
    except (TypeError, ValueError) as exc:
        raise LangGraphNormalizationError("LangGraph stream payload is not serializable") from exc
    if not isinstance(converted, dict):
        raise LangGraphNormalizationError("normalized payload must be a mapping")
    return converted


def _to_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("naive datetime is not serializable")
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    if type(value).__name__ == "Interrupt" and hasattr(value, "value"):
        return {"value": _to_json_value(value.value), "id": getattr(value, "id", None)}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_json_value(model_dump())
    raise TypeError(type(value).__name__)
