"""Pydantic domain models for AgentGuard executions and traces."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Annotated, Any, TypeAlias
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentguard.core.enums import RunStatus, StepStatus, StepType, ToolCallStatus

JsonValue: TypeAlias = Any
JsonObject: TypeAlias = dict[str, Any]
NonNegativeInt = Annotated[int, Field(ge=0)]


def _copy_json(value: JsonObject | JsonValue) -> JsonObject | JsonValue:
    """Copy JSON input so model state does not share mutable references."""
    return deepcopy(value)


def _require_timezone(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value


def _validate_order(model: BaseModel) -> BaseModel:
    started_at = getattr(model, "started_at", None)
    finished_at = getattr(model, "finished_at", None)
    if started_at is not None and finished_at is not None and finished_at < started_at:
        raise ValueError("finished_at cannot precede started_at")
    return model


class AgentRun(BaseModel):
    """A single agent execution."""

    id: UUID = Field(default_factory=uuid4)
    agent_name: str
    status: RunStatus = RunStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    metadata: JsonObject = Field(default_factory=dict)

    @field_validator("agent_name")
    @classmethod
    def validate_agent_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("agent_name cannot be empty")
        return value

    _validate_timestamps = field_validator("started_at", "finished_at")(_require_timezone)
    _copy_metadata = field_validator("metadata", mode="before")(_copy_json)
    _validate_timestamp_order = model_validator(mode="after")(_validate_order)


class TraceStep(BaseModel):
    """An ordered step within a trace."""

    id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    sequence: NonNegativeInt
    name: str
    step_type: StepType
    status: StepStatus = StepStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    parent_step_id: UUID | None = None
    metadata: JsonObject = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name cannot be empty")
        return value

    _validate_timestamps = field_validator("started_at", "finished_at")(_require_timezone)
    _copy_metadata = field_validator("metadata", mode="before")(_copy_json)
    _validate_timestamp_order = model_validator(mode="after")(_validate_order)


class TraceEvent(BaseModel):
    """An immutable normalized event in an agent run."""

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    step_id: UUID | None = None
    sequence: NonNegativeInt
    event_type: str
    timestamp: datetime
    payload: JsonObject = Field(default_factory=dict)

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("event_type cannot be empty")
        return value

    _validate_timestamp = field_validator("timestamp")(_require_timezone)
    _copy_payload = field_validator("payload", mode="before")(_copy_json)


class Trace(BaseModel):
    """Structured execution trace for one agent run."""

    id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    steps: list[TraceStep] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)

    _validate_created_at = field_validator("created_at")(_require_timezone)


class ToolCall(BaseModel):
    """A tool invocation associated with a tool-related trace step."""

    id: UUID = Field(default_factory=uuid4)
    step_id: UUID
    tool_name: str
    input: JsonObject = Field(default_factory=dict)
    output: JsonValue | None = None
    status: ToolCallStatus = ToolCallStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None

    @field_validator("tool_name")
    @classmethod
    def validate_tool_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("tool_name cannot be empty")
        return value

    _validate_timestamps = field_validator("started_at", "finished_at")(_require_timezone)
    _copy_input = field_validator("input", mode="before")(_copy_json)
    _copy_output = field_validator("output", mode="before")(_copy_json)
    _validate_timestamp_order = model_validator(mode="after")(_validate_order)
