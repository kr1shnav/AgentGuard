from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agentguard.core.enums import EventType
from agentguard.integrations.langgraph import (
    LangGraphNormalizationError,
    UnsupportedStreamModeError,
    normalize_multi_mode_item,
    normalize_stream_item,
)

RUN_ID = uuid4()
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_updates_map_to_step_completion_and_preserve_node_metadata() -> None:
    chunk = {"weather_node": {"answer": "sunny", "nested": {"value": 1}}}
    event = normalize_stream_item("updates", chunk, run_id=RUN_ID, timestamp=STAMP)

    assert event.event_type == EventType.STEP_COMPLETED
    assert event.run_id == RUN_ID
    assert event.timestamp == STAMP
    assert event.payload["update"] == chunk
    assert event.sequence == 0


def test_messages_map_documented_tuple_to_agent_message() -> None:
    message = {"content": "hello", "id": "message-1"}
    metadata = {"langgraph_node": "model", "graph_id": "nested"}
    event = normalize_stream_item("messages", (message, metadata), run_id=RUN_ID)

    assert event.event_type == EventType.AGENT_MESSAGE
    assert event.payload["message"] == message
    assert event.payload["metadata"] == metadata


@pytest.mark.parametrize("mode", ["custom", "debug"])
def test_custom_and_debug_are_preserved_as_custom_events(mode: str) -> None:
    event = normalize_stream_item(mode, {"node": "worker", "state": [1, 2]}, run_id=RUN_ID)

    assert event.event_type == EventType.CUSTOM
    assert event.payload["stream_mode"] == mode


def test_multi_mode_item_uses_same_normalization() -> None:
    event = normalize_multi_mode_item(("custom", {"progress": 50}), run_id=RUN_ID)

    assert event.event_type == EventType.CUSTOM
    assert event.payload["custom"] == {"progress": 50}


@pytest.mark.parametrize("mode", ["values", "checkpoints", "tasks"])
def test_public_diagnostic_modes_are_preserved_as_custom_events(mode: str) -> None:
    event = normalize_stream_item(mode, {"value": 1}, run_id=RUN_ID)

    assert event.event_type == EventType.CUSTOM
    assert event.payload == {"stream_mode": mode, mode: {"value": 1}}


def test_identifiers_are_not_fabricated_and_source_metadata_is_untouched() -> None:
    source = {"node": "child", "metadata": {"parent_ns": ["root", "child"]}}
    before = repr(source)
    event = normalize_stream_item("debug", source, run_id=RUN_ID, timestamp=STAMP)

    assert event.id is not None
    assert event.run_id == RUN_ID
    assert event.payload["debug"] == source
    assert repr(source) == before


def test_missing_optional_fields_are_safe() -> None:
    event = normalize_stream_item("messages", ({"content": ""}, {}), run_id=RUN_ID)

    assert event.payload["metadata"] == {}


def test_unknown_modes_and_malformed_shapes_raise_integration_errors() -> None:
    with pytest.raises(UnsupportedStreamModeError):
        normalize_stream_item("events", {}, run_id=RUN_ID)
    with pytest.raises(LangGraphNormalizationError):
        normalize_stream_item("messages", {"content": "wrong shape"}, run_id=RUN_ID)
    with pytest.raises(LangGraphNormalizationError):
        normalize_multi_mode_item(("messages", ({}, [])), run_id=RUN_ID)


def test_non_serializable_values_raise_instead_of_being_misleading() -> None:
    with pytest.raises(LangGraphNormalizationError) as error:
        normalize_stream_item("custom", {"bad": object()}, run_id=RUN_ID)

    assert isinstance(error.value.__cause__, TypeError)


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(LangGraphNormalizationError):
        normalize_stream_item(
            "updates", {"node": {}}, run_id=RUN_ID, timestamp=datetime(2026, 1, 1)
        )


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        ({"a": None}, {"name": "a", "step_kind": "node"}),
        ({"a": [{"x": 1}, {"x": 2}]}, {"name": "a", "step_kind": "node"}),
        (
            {"a": {}, "__metadata__": {"cached": True}},
            {"name": "a", "step_kind": "node", "cached": True},
        ),
        ({"a": {}, "b": {}}, {}),
        ({}, {}),
        (None, {}),
    ],
)
def test_updates_name_their_node_only_if_it_is_unambiguous(chunk, expected) -> None:
    payload = normalize_stream_item("updates", chunk, run_id=uuid4()).payload
    assert payload.pop("source") == {"framework": "langgraph"}
    assert payload == {"stream_mode": "updates", "update": chunk, **expected}
