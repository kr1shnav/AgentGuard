"""Capabilities exposed by framework adapters."""

from enum import StrEnum


class AdapterCapability(StrEnum):
    """A capture feature an adapter can provide."""

    RUN_LIFECYCLE = "run_lifecycle"
    STEP_EVENTS = "step_events"
    LLM_EVENTS = "llm_events"
    TOOL_EVENTS = "tool_events"
    AGENT_MESSAGES = "agent_messages"
    STREAMING_EVENTS = "streaming_events"
    NESTED_AGENT_EXECUTION = "nested_agent_execution"


REQUIRED_CAPABILITIES = frozenset({AdapterCapability.RUN_LIFECYCLE})
