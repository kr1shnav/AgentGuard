"""LangChain callback handler which captures and forwards callback records.

This is the only module of the integration importing LangChain at module level;
it must therefore be imported lazily. Apart from clock readings of open
operations it holds no state; interpretation belongs to the normalizer and the
observation.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from agentguard.integrations.langchain.events import (
    CallbackKind,
    Component,
    LangChainCallbackEvent,
)

if TYPE_CHECKING:
    from typing import Self

    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.documents import Document
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult
    from tenacity import RetryCallState

_LOGGER = logging.getLogger(__name__)
# LangChain passes a streamed chain's input as ``inputs`` when the chain ends.
_EXTRA_FIELDS = ("invocation_params", "tool_call_id", "inputs")


class AgentGuardCallbackHandler(BaseCallbackHandler):
    """Forward each callback to ``sink`` and each capture failure to ``on_failure``.

    No ``Exception`` leaves a callback, so user execution is not disturbed.
    Both callables may be called from several threads at once.
    """

    raise_error = False
    # Preserves callback order in asynchronous execution.
    run_inline = True

    def __init__(
        self,
        sink: Callable[[LangChainCallbackEvent], None],
        on_failure: Callable[[Exception], None],
    ) -> None:
        self._sink = sink
        self._on_failure = on_failure
        # Monotonic start and first token of each open operation.
        self._clocks: dict[UUID, tuple[float, float | None]] = {}

    def __copy__(self) -> Self:
        """Return the same handler; a copied config belongs to the same observation."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Return the same handler, whose sink may hold uncopyable resources."""
        return self

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the start of a chain."""
        self._forward(
            CallbackKind.CHAIN_START,
            inputs,
            run_id,
            parent_run_id,
            kwargs,
            component=Component.CHAIN,
            serialized=serialized,
            tags=tags,
            metadata=metadata,
        )

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the end of a chain."""
        self._forward(CallbackKind.CHAIN_END, outputs, run_id, parent_run_id, kwargs)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the failure of a chain."""
        self._forward(CallbackKind.CHAIN_ERROR, error, run_id, parent_run_id, kwargs)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the start of a text completion model."""
        self._forward(
            CallbackKind.LLM_START,
            prompts,
            run_id,
            parent_run_id,
            kwargs,
            component=Component.LLM,
            serialized=serialized,
            tags=tags,
            metadata=metadata,
        )

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the start of a chat model."""
        self._forward(
            CallbackKind.LLM_START,
            messages,
            run_id,
            parent_run_id,
            kwargs,
            component=Component.CHAT_MODEL,
            serialized=serialized,
            tags=tags,
            metadata=metadata,
        )

    def on_llm_new_token(
        self, token: Any, *, chunk: Any = None, run_id: UUID, **kwargs: Any
    ) -> None:
        """Note when a streamed model call delivers its first content."""
        try:
            started, first = self._clocks.get(run_id, (None, None))
            if started is None or first is not None:
                return
            # Leading chunks can be empty, and those of tool calls have no text.
            if token or getattr(getattr(chunk, "message", None), "tool_call_chunks", None):
                self._clocks[run_id] = (started, time.perf_counter())
        except Exception as error:
            self._report(CallbackKind.LLM_START, error)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the end of a text completion or chat model."""
        self._forward(CallbackKind.LLM_END, response, run_id, parent_run_id, kwargs, tags=tags)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the failure of a text completion or chat model."""
        self._forward(CallbackKind.LLM_ERROR, error, run_id, parent_run_id, kwargs, tags=tags)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the start of a tool, preferring its structured input."""
        self._forward(
            CallbackKind.TOOL_START,
            input_str if inputs is None else inputs,
            run_id,
            parent_run_id,
            kwargs,
            component=Component.TOOL,
            serialized=serialized,
            tags=tags,
            metadata=metadata,
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the end of a tool."""
        self._forward(CallbackKind.TOOL_END, output, run_id, parent_run_id, kwargs)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the failure of a tool."""
        self._forward(CallbackKind.TOOL_ERROR, error, run_id, parent_run_id, kwargs)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the start of a retriever."""
        self._forward(
            CallbackKind.RETRIEVER_START,
            query,
            run_id,
            parent_run_id,
            kwargs,
            component=Component.RETRIEVER,
            serialized=serialized,
            tags=tags,
            metadata=metadata,
        )

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the end of a retriever."""
        self._forward(CallbackKind.RETRIEVER_END, documents, run_id, parent_run_id, kwargs)

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the failure of a retriever."""
        self._forward(CallbackKind.RETRIEVER_ERROR, error, run_id, parent_run_id, kwargs)

    def on_retry(
        self,
        retry_state: RetryCallState,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture a retry of the operation ``run_id``."""
        self._forward(CallbackKind.RETRY, retry_state, run_id, parent_run_id, kwargs)

    def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture an event dispatched by user code."""
        self._forward(
            CallbackKind.CUSTOM_EVENT,
            data,
            run_id,
            kwargs.get("parent_run_id"),
            {**kwargs, "name": name},
            tags=tags,
            metadata=metadata,
        )

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture an action chosen by an agent."""
        self._forward(CallbackKind.AGENT_ACTION, action, run_id, parent_run_id, kwargs)

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Capture the final answer of an agent."""
        self._forward(CallbackKind.AGENT_FINISH, finish, run_id, parent_run_id, kwargs)

    def _forward(
        self,
        kind: CallbackKind,
        data: Any,
        run_id: UUID,
        parent_run_id: UUID | None,
        kwargs: dict[str, Any],
        *,
        component: Component | None = None,
        serialized: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        timestamp = datetime.now(timezone.utc)
        try:
            timing = self._timing(kind, run_id)
            name = kwargs.get("name")
            self._sink(
                LangChainCallbackEvent(
                    kind=kind,
                    run_id=run_id,
                    timestamp=timestamp,
                    parent_run_id=parent_run_id,
                    name=_serialized_name(serialized) if name is None else name,
                    component=component,
                    data=data,
                    tags=tags,
                    metadata=metadata,
                    timing=timing,
                    extra={
                        key: kwargs[key] for key in _EXTRA_FIELDS if kwargs.get(key) is not None
                    },
                )
            )
        except Exception as error:
            self._report(kind, error)

    def _timing(self, kind: CallbackKind, run_id: UUID) -> dict[str, float] | None:
        """Start the clock of an operation, or stop and read it at the end."""
        now = time.perf_counter()
        if kind.is_start:
            self._clocks[run_id] = (now, None)
        if not kind.is_terminal:
            return None
        started, first = self._clocks.pop(run_id, (None, None))
        if started is None:
            return None
        timing = {"duration_seconds": now - started}
        if first is not None:
            timing["time_to_first_token_seconds"] = first - started
        return timing

    def _report(self, kind: CallbackKind, error: Exception) -> None:
        try:
            self._on_failure(error)
        except Exception as report_error:
            # Only types are logged: messages may contain captured content.
            _LOGGER.error(
                "LangChain %s callback failed with %s and could not be reported: %s",
                kind,
                type(error).__name__,
                type(report_error).__name__,
            )


def _serialized_name(serialized: Any) -> str | None:
    """Return the component name in LangChain's serialized form, if usable."""
    try:
        if not isinstance(serialized, Mapping):
            return None
        name = serialized.get("name")
        if isinstance(name, str):
            return name
        path = serialized.get("id")
        if isinstance(path, (list, tuple)) and path and isinstance(path[-1], str):
            return path[-1]
    except Exception:
        # The name is descriptive only; the operation is still recorded.
        pass
    return None
