from datetime import datetime, timedelta, timezone

import pytest

from agentguard.core.enums import RunStatus, StepStatus, ToolCallStatus
from agentguard.core.exceptions import AgentGuardError, InvalidStateTransitionError
from agentguard.core.lifecycle import (
    cancel_run,
    complete_run,
    complete_step,
    complete_tool_call,
    fail_run,
    fail_step,
    fail_tool_call,
    skip_step,
    start_run,
    start_step,
    start_tool_call,
    timeout_run,
)
from agentguard.core.models import AgentRun, ToolCall, TraceStep

UTC = timezone.utc


def _step() -> TraceStep:
    return TraceStep(
        trace_id=AgentRun(agent_name="agent").id,
        sequence=0,
        name="step",
        step_type="custom",
    )


def _call() -> ToolCall:
    return ToolCall(step_id=AgentRun(agent_name="agent").id, tool_name="search")


def test_agent_run_allowed_transitions() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    finish = start + timedelta(seconds=1)

    assert start_run(AgentRun(agent_name="agent"), timestamp=start).status is RunStatus.RUNNING
    for transition, expected in (
        (complete_run, RunStatus.COMPLETED),
        (fail_run, RunStatus.FAILED),
        (cancel_run, RunStatus.CANCELLED),
        (timeout_run, RunStatus.TIMED_OUT),
    ):
        run = start_run(AgentRun(agent_name="agent"), timestamp=start)
        updated = transition(run, timestamp=finish)
        assert updated.status is expected
        assert updated.started_at == start
        assert updated.finished_at == finish


@pytest.mark.parametrize("transition", [start_run, complete_run, fail_run, cancel_run, timeout_run])
def test_invalid_agent_run_transitions(transition) -> None:
    invalid_source = (
        start_run(AgentRun(agent_name="agent"))
        if transition is start_run
        else AgentRun(agent_name="agent")
    )
    with pytest.raises(InvalidStateTransitionError):
        transition(invalid_source)

    terminal = complete_run(start_run(AgentRun(agent_name="agent")))
    with pytest.raises(InvalidStateTransitionError):
        transition(terminal)


def test_trace_step_allowed_transitions() -> None:
    step = _step()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    finish = start + timedelta(seconds=1)

    running = start_step(step, timestamp=start)
    assert running.status is StepStatus.RUNNING
    assert running.started_at == start
    assert complete_step(running, timestamp=finish).status is StepStatus.COMPLETED
    assert fail_step(running, timestamp=finish).status is StepStatus.FAILED
    assert skip_step(step, timestamp=finish).status is StepStatus.SKIPPED


@pytest.mark.parametrize("transition", [start_step, skip_step])
def test_invalid_pending_step_transitions(transition) -> None:
    running = start_step(_step())
    with pytest.raises(InvalidStateTransitionError):
        transition(running)


@pytest.mark.parametrize("transition", [complete_step, fail_step])
def test_invalid_non_running_step_transitions(transition) -> None:
    with pytest.raises(InvalidStateTransitionError):
        transition(_step())
    terminal = complete_step(start_step(_step()))
    with pytest.raises(InvalidStateTransitionError):
        transition(terminal)


def test_tool_call_allowed_transitions() -> None:
    call = _call()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    finish = start + timedelta(seconds=1)

    running = start_tool_call(call, timestamp=start)
    assert running.status is ToolCallStatus.RUNNING
    assert running.started_at == start
    assert complete_tool_call(running, timestamp=finish).status is ToolCallStatus.COMPLETED
    assert fail_tool_call(running, timestamp=finish).status is ToolCallStatus.FAILED


@pytest.mark.parametrize("transition", [start_tool_call, complete_tool_call, fail_tool_call])
def test_invalid_tool_call_transitions(transition) -> None:
    invalid_source = start_tool_call(_call()) if transition is start_tool_call else _call()
    with pytest.raises(InvalidStateTransitionError):
        transition(invalid_source)

    terminal = complete_tool_call(start_tool_call(_call()))
    with pytest.raises(InvalidStateTransitionError):
        transition(terminal)


def test_automatic_and_explicit_timestamps() -> None:
    run = start_run(AgentRun(agent_name="agent"))
    assert run.started_at is not None
    assert run.started_at.tzinfo is not None

    explicit = datetime(2026, 1, 1, tzinfo=UTC)
    assert start_run(AgentRun(agent_name="agent"), timestamp=explicit).started_at == explicit


def test_timestamp_ordering_and_timezone_validation() -> None:
    start = datetime(2026, 1, 2, tzinfo=UTC)
    earlier = start - timedelta(seconds=1)
    run = start_run(AgentRun(agent_name="agent"), timestamp=start)

    with pytest.raises(ValueError, match="finished_at cannot precede"):
        complete_run(run, timestamp=earlier)
    with pytest.raises(ValueError, match="timezone-aware"):
        start_run(AgentRun(agent_name="agent"), timestamp=datetime.now())


def test_transitions_return_validated_replacements_and_preserve_data() -> None:
    run = AgentRun(agent_name="agent", metadata={"key": "value"})
    updated = start_run(run, timestamp=datetime(2026, 1, 1, tzinfo=UTC))

    assert updated is not run
    assert updated.id == run.id
    assert updated.metadata == run.metadata
    assert run.status is RunStatus.PENDING
    assert run.started_at is None


def test_invalid_transition_exception_inheritance() -> None:
    assert issubclass(InvalidStateTransitionError, AgentGuardError)
