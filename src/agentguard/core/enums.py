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


class ErrorCategory(StrEnum):
    """Categories of errors which can be determined from the exception class."""

    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    RATE_LIMIT = "rate_limit"
    AUTHENTICATION = "authentication"
    CONNECTION = "connection"
    LIMIT_EXCEEDED = "limit_exceeded"
    GUARDRAIL = "guardrail"
    INVALID_OUTPUT = "invalid_output"
    UNCLASSIFIED = "unclassified"


class EventType(StrEnum):
    """Standard categories for normalized trace events."""

    RUN_STARTED = "run_started"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"
    LLM_STARTED = "llm_started"
    LLM_COMPLETED = "llm_completed"
    LLM_FAILED = "llm_failed"
    TOOL_STARTED = "tool_started"
    TOOL_COMPLETED = "tool_completed"
    TOOL_FAILED = "tool_failed"
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    AGENT_MESSAGE = "agent_message"
    CUSTOM = "custom"
