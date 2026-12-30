"""Immutable records of LangChain callbacks, independent of LangChain itself."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID


class CallbackKind(StrEnum):
    """The LangChain callback which produced a record."""

    CHAIN_START = "chain_start"
    CHAIN_END = "chain_end"
    CHAIN_ERROR = "chain_error"
    LLM_START = "llm_start"
    LLM_END = "llm_end"
    LLM_ERROR = "llm_error"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    TOOL_ERROR = "tool_error"
    RETRIEVER_START = "retriever_start"
    RETRIEVER_END = "retriever_end"
    RETRIEVER_ERROR = "retriever_error"
    RETRY = "retry"
    CUSTOM_EVENT = "custom_event"
    AGENT_ACTION = "agent_action"
    AGENT_FINISH = "agent_finish"

    @property
    def is_start(self) -> bool:
        """Return whether this callback opens an operation."""
        return self.value.endswith("_start")

    @property
    def is_error(self) -> bool:
        """Return whether this callback ends an operation with an exception."""
        return self.value.endswith("_error")

    @property
    def is_terminal(self) -> bool:
        """Return whether this callback ends an operation."""
        return self.is_error or self.value.endswith("_end")


class Component(StrEnum):
    """The kind of LangChain component performing an operation."""

    CHAIN = "chain"
    LLM = "llm"
    CHAT_MODEL = "chat_model"
    TOOL = "tool"
    RETRIEVER = "retriever"


@dataclass(frozen=True, slots=True)
class LangChainCallbackEvent:
    """One callback as received, before normalization.

    ``data`` is the input, output, exception, or custom data, depending on
    ``kind``. ``extra`` holds ``invocation_params``, ``tool_call_id``, and the
    ``inputs`` of a streamed chain, which are known only at its end. Both fields
    can contain sensitive values and are therefore excluded from ``repr``.
    ``timing`` holds the measured durations of an ended operation.
    """

    kind: CallbackKind
    run_id: UUID
    timestamp: datetime
    parent_run_id: UUID | None = None
    name: str | None = None
    component: Component | None = None
    data: Any = field(default=None, repr=False)
    tags: Sequence[str] | None = None
    metadata: Mapping[str, Any] | None = field(default=None, repr=False)
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False)
    timing: Mapping[str, float] | None = None
