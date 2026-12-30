"""Immutable records of observed SDK activity, independent of the SDK itself."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, StrEnum
from typing import Any


class Phase(StrEnum):
    """The transition of a step which a record reports."""

    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"


class StepKind(StrEnum):
    """The kind of activity performed by a step."""

    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    HANDOFF = "handoff"
    GUARDRAIL = "guardrail"
    MCP_TOOLS = "mcp_tools"
    CUSTOM = "custom"


class Mechanism(StrEnum):
    """The SDK mechanism which delivered the signal."""

    SPAN = "span"
    HOOK = "hook"


class Missing(Enum):
    """Marks content which was not observed, as opposed to an observed ``None``."""

    MISSING = "missing"


MISSING = Missing.MISSING


@dataclass(frozen=True, slots=True)
class StepError:
    """The failure of a step. Spans report text, not exceptions."""

    type: str
    message: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentsEvent:
    """One observed transition of a step, before normalization.

    ``source_id`` identifies the step within its run and ``parent_source_id``
    the nearest recorded step enclosing it. ``span_id`` and ``parent_span_id``
    are the SDK's own identifiers. ``signal`` is the span type or hook name.
    Fields which can contain sensitive values are excluded from ``repr``.
    """

    phase: Phase
    kind: StepKind
    source_id: str
    timestamp: datetime
    mechanism: Mechanism
    signal: str | None = None
    parent_source_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None
    trace_id: str | None = None
    name: str | None = None
    agent: str | None = None
    input: Any = field(default=MISSING, repr=False)
    output: Any = field(default=MISSING, repr=False)
    error: StepError | None = None
    model: str | None = None
    usage: Mapping[str, Any] | None = None
    tool_call_id: str | None = None
    handled: bool = False
    from_agent: str | None = None
    to_agent: str | None = None
    triggered: bool | None = None
    tools: Sequence[str] | None = None
    handoffs: Sequence[str] | None = None
    output_type: str | None = None
