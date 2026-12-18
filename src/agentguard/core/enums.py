"""Enumerations used by the AgentGuard core domain."""

from enum import StrEnum


class RunStatus(StrEnum):
    """Lifecycle status for an agent run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class StepStatus(StrEnum):
    """Lifecycle status for a trace step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepType(StrEnum):
    """Category of a trace step."""

    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    AGENT_MESSAGE = "agent_message"
    CUSTOM = "custom"


class ToolCallStatus(StrEnum):
    """Lifecycle status for a tool call."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
