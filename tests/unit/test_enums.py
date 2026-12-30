from enum import StrEnum

import pytest
from pydantic import ValidationError as PydanticValidationError

from agentguard.core import EventType
from agentguard.core.enums import RunStatus, StepStatus, StepType, ToolCallStatus
from agentguard.core.models import AgentRun, ToolCall, TraceStep


@pytest.mark.parametrize(
    ("enum_type", "values"),
    [
        (RunStatus, ["pending", "running", "completed", "failed", "cancelled", "timed_out"]),
        (StepStatus, ["pending", "running", "completed", "failed", "skipped"]),
        (StepType, ["llm_call", "tool_call", "agent_message", "custom"]),
        (ToolCallStatus, ["pending", "running", "completed", "failed"]),
        (
            EventType,
            [
                "run_started",
                "run_completed",
                "run_failed",
                "llm_started",
                "llm_completed",
                "llm_failed",
                "tool_started",
                "tool_completed",
                "tool_failed",
                "step_started",
                "step_completed",
                "step_failed",
                "agent_message",
                "custom",
            ],
        ),
    ],
)
def test_enums_are_string_enums(enum_type: type[StrEnum], values: list[str]) -> None:
    assert issubclass(enum_type, StrEnum)
    assert [member.value for member in enum_type] == values


def test_pydantic_validates_enum_values() -> None:
    run = AgentRun(agent_name="support-agent", status="running")
    step = TraceStep(
        trace_id=run.id,
        sequence=0,
        name="answer",
        step_type="agent_message",
    )
    tool = ToolCall(step_id=step.id, tool_name="search", status="completed")

    assert run.status is RunStatus.RUNNING
    assert step.step_type is StepType.AGENT_MESSAGE
    assert tool.status is ToolCallStatus.COMPLETED

    with pytest.raises(PydanticValidationError):
        AgentRun(agent_name="support-agent", status="unknown")


def test_event_type_values_compare_equal_to_strings() -> None:
    assert EventType.RUN_STARTED == "run_started"
    assert str(EventType.RUN_STARTED) == "run_started"
