"""Validated execution lifecycle transitions for AgentGuard domain models."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TypeVar

from pydantic import BaseModel

from agentguard.core.enums import RunStatus, StepStatus, ToolCallStatus
from agentguard.core.exceptions import InvalidStateTransitionError
from agentguard.core.models import AgentRun, ToolCall, TraceStep

ModelT = TypeVar("ModelT", bound=BaseModel)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: datetime | None) -> datetime:
    timestamp = value if value is not None else _utc_now()
    if timestamp.tzinfo is None:
        raise ValueError("lifecycle timestamps must be timezone-aware")
    return timestamp


def _transition(
    model: ModelT,
    *,
    allowed_from: set[object],
    current_status: object,
    updates: dict[str, object],
) -> ModelT:
    if current_status not in allowed_from:
        raise InvalidStateTransitionError(
            f"cannot transition {type(model).__name__} from {current_status!s}"
        )

    data = model.model_dump()
    data.update(updates)
    return type(model).model_validate(data)


def start_run(run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
    """Start a pending run."""
    return _transition(
        run,
        allowed_from={RunStatus.PENDING},
        current_status=run.status,
        updates={"status": RunStatus.RUNNING, "started_at": _timestamp(timestamp)},
    )


def complete_run(run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
    """Complete a running run."""
    return _finish_run(run, RunStatus.COMPLETED, timestamp)


def fail_run(run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
    """Fail a running run."""
    return _finish_run(run, RunStatus.FAILED, timestamp)


def cancel_run(run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
    """Cancel a running run."""
    return _finish_run(run, RunStatus.CANCELLED, timestamp)


def timeout_run(run: AgentRun, *, timestamp: datetime | None = None) -> AgentRun:
    """Time out a running run."""
    return _finish_run(run, RunStatus.TIMED_OUT, timestamp)


def _finish_run(run: AgentRun, status: RunStatus, timestamp: datetime | None) -> AgentRun:
    finished_at = _timestamp(timestamp)
    if timestamp is None and run.started_at is not None and finished_at < run.started_at:
        # The clock was set back. The end is unknown, but the run did end.
        finished_at = None
    return _transition(
        run,
        allowed_from={RunStatus.RUNNING},
        current_status=run.status,
        updates={"status": status, "finished_at": finished_at},
    )


def start_step(step: TraceStep, *, timestamp: datetime | None = None) -> TraceStep:
    """Start a pending trace step."""
    return _transition(
        step,
        allowed_from={StepStatus.PENDING},
        current_status=step.status,
        updates={"status": StepStatus.RUNNING, "started_at": _timestamp(timestamp)},
    )


def skip_step(step: TraceStep, *, timestamp: datetime | None = None) -> TraceStep:
    """Skip a pending trace step."""
    return _transition(
        step,
        allowed_from={StepStatus.PENDING},
        current_status=step.status,
        updates={"status": StepStatus.SKIPPED, "finished_at": _timestamp(timestamp)},
    )


def complete_step(step: TraceStep, *, timestamp: datetime | None = None) -> TraceStep:
    """Complete a running trace step."""
    return _finish_step(step, StepStatus.COMPLETED, timestamp)


def fail_step(step: TraceStep, *, timestamp: datetime | None = None) -> TraceStep:
    """Fail a running trace step."""
    return _finish_step(step, StepStatus.FAILED, timestamp)


def _finish_step(step: TraceStep, status: StepStatus, timestamp: datetime | None) -> TraceStep:
    return _transition(
        step,
        allowed_from={StepStatus.RUNNING},
        current_status=step.status,
        updates={"status": status, "finished_at": _timestamp(timestamp)},
    )


def start_tool_call(call: ToolCall, *, timestamp: datetime | None = None) -> ToolCall:
    """Start a pending tool call."""
    return _transition(
        call,
        allowed_from={ToolCallStatus.PENDING},
        current_status=call.status,
        updates={"status": ToolCallStatus.RUNNING, "started_at": _timestamp(timestamp)},
    )


def complete_tool_call(call: ToolCall, *, timestamp: datetime | None = None) -> ToolCall:
    """Complete a running tool call."""
    return _finish_tool_call(call, ToolCallStatus.COMPLETED, timestamp)


def fail_tool_call(call: ToolCall, *, timestamp: datetime | None = None) -> ToolCall:
    """Fail a running tool call."""
    return _finish_tool_call(call, ToolCallStatus.FAILED, timestamp)


def _finish_tool_call(
    call: ToolCall, status: ToolCallStatus, timestamp: datetime | None
) -> ToolCall:
    return _transition(
        call,
        allowed_from={ToolCallStatus.RUNNING},
        current_status=call.status,
        updates={"status": status, "finished_at": _timestamp(timestamp)},
    )
