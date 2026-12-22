from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError as PydanticValidationError

from agentguard.core import EventType
from agentguard.core.exceptions import (
    AgentGuardError,
    IntegrationError,
    RunNotFoundError,
    TraceNotFoundError,
    ValidationError,
)
from agentguard.core.models import AgentRun, ToolCall, Trace, TraceEvent, TraceStep

UTC = timezone.utc


def test_ids_are_generated_automatically() -> None:
    first = AgentRun(agent_name="agent")
    second = AgentRun(agent_name="agent")

    assert isinstance(first.id, UUID)
    assert first.id != second.id


def test_valid_models_and_relationships() -> None:
    run = AgentRun(agent_name="assistant", started_at=datetime.now(UTC))
    trace = Trace(run_id=run.id)
    step = TraceStep(
        trace_id=trace.id,
        sequence=0,
        name="lookup",
        step_type="tool_call",
        status="running",
    )
    event = TraceEvent(
        run_id=run.id,
        step_id=step.id,
        sequence=0,
        event_type="step.started",
        timestamp=datetime.now(UTC),
        payload={"source": "adapter", "tags": ["tool"]},
    )

    assert trace.created_at.tzinfo is not None
    assert step.trace_id == trace.id
    assert event.run_id == run.id
    assert event.step_id == step.id


def test_trace_event_accepts_event_type_enum_and_serializes_as_string() -> None:
    event = TraceEvent(
        run_id=uuid4(),
        sequence=0,
        event_type=EventType.RUN_STARTED,
        timestamp=datetime.now(UTC),
    )

    assert event.event_type == "run_started"
    assert event.model_dump(mode="json")["event_type"] == "run_started"


def test_trace_event_accepts_arbitrary_custom_event_strings() -> None:
    event = TraceEvent(
        run_id=uuid4(),
        sequence=0,
        event_type="provider_specific.signal",
        timestamp=datetime.now(UTC),
    )

    assert event.event_type == "provider_specific.signal"


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: AgentRun(agent_name=""),
        lambda: AgentRun(agent_name="   "),
        lambda: TraceStep(trace_id=uuid4(), sequence=0, name="", step_type="custom"),
        lambda: ToolCall(step_id=uuid4(), tool_name=""),
        lambda: TraceEvent(run_id=uuid4(), sequence=0, event_type="", timestamp=datetime.now(UTC)),
    ],
)
def test_empty_names_are_rejected(model_factory) -> None:
    with pytest.raises(PydanticValidationError):
        model_factory()


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: TraceStep(trace_id=uuid4(), sequence=-1, name="step", step_type="custom"),
        lambda: TraceEvent(
            run_id=uuid4(), sequence=-1, event_type="event", timestamp=datetime.now(UTC)
        ),
    ],
)
def test_negative_sequences_are_rejected(model_factory) -> None:
    with pytest.raises(PydanticValidationError):
        model_factory()


def test_naive_datetimes_are_rejected() -> None:
    naive = datetime.now()

    with pytest.raises(PydanticValidationError):
        AgentRun(agent_name="agent", started_at=naive)
    with pytest.raises(PydanticValidationError):
        Trace(run_id=uuid4(), created_at=naive)
    with pytest.raises(PydanticValidationError):
        TraceEvent(run_id=uuid4(), sequence=0, event_type="event", timestamp=naive)


def test_finished_timestamp_cannot_precede_start() -> None:
    started = datetime.now(UTC)
    finished = started - timedelta(seconds=1)

    with pytest.raises(PydanticValidationError):
        AgentRun(agent_name="agent", started_at=started, finished_at=finished)
    with pytest.raises(PydanticValidationError):
        TraceStep(
            trace_id=uuid4(),
            sequence=0,
            name="step",
            step_type="custom",
            started_at=started,
            finished_at=finished,
        )
    with pytest.raises(PydanticValidationError):
        ToolCall(step_id=uuid4(), tool_name="tool", started_at=started, finished_at=finished)


def test_optional_fields_have_defaults() -> None:
    run = AgentRun(agent_name="agent")
    step = TraceStep(trace_id=uuid4(), sequence=0, name="step", step_type="custom")
    call = ToolCall(step_id=step.id, tool_name="tool")

    assert run.started_at is None
    assert run.finished_at is None
    assert run.metadata == {}
    assert call.output is None
    assert call.error is None


def test_trace_event_is_immutable() -> None:
    event = TraceEvent(run_id=uuid4(), sequence=0, event_type="event", timestamp=datetime.now(UTC))

    with pytest.raises(PydanticValidationError):
        event.sequence = 1


def test_json_data_is_accepted_and_copied() -> None:
    metadata = {"nested": {"enabled": True}, "items": [1, "two"]}
    payload = {"result": ["ok", {"count": 1}]}
    run = AgentRun(agent_name="agent", metadata=metadata)
    event = TraceEvent(
        run_id=run.id,
        sequence=0,
        event_type="result",
        timestamp=datetime.now(UTC),
        payload=payload,
    )

    metadata["nested"]["enabled"] = False
    payload["result"].append("later")

    assert run.metadata["nested"]["enabled"] is True
    assert event.payload["result"] == ["ok", {"count": 1}]


def test_tool_call_construction_and_validation() -> None:
    step = TraceStep(trace_id=uuid4(), sequence=0, name="search", step_type="tool_call")
    call = ToolCall(
        step_id=step.id,
        tool_name="search",
        input={"query": "AgentGuard"},
        output={"matches": 2},
        status="completed",
    )

    assert call.step_id == step.id
    assert call.input == {"query": "AgentGuard"}
    assert call.output == {"matches": 2}


def test_exception_hierarchy() -> None:
    assert issubclass(ValidationError, AgentGuardError)
    assert issubclass(RunNotFoundError, AgentGuardError)
    assert issubclass(TraceNotFoundError, AgentGuardError)
    assert issubclass(IntegrationError, AgentGuardError)
