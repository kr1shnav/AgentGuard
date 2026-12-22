"""Dispatch normalized trace events to registered handlers."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import TypeAlias

from agentguard.core.enums import EventType
from agentguard.core.models import TraceEvent

Handler: TypeAlias = Callable[[TraceEvent], object | Awaitable[object]]
EventName: TypeAlias = str | EventType


class EventDispatcher:
    """Route events to handlers in registration order.

    Handler failures are collected after all matching handlers have been given
    an opportunity to run and are raised as an ``ExceptionGroup``. The
    original exceptions are retained as members of that group.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = {}

    def register(self, event_type: EventName, handler: Handler) -> None:
        """Register ``handler`` for an event type, ignoring duplicates."""
        event_name = str(event_type)
        handlers = self._handlers.setdefault(event_name, [])
        if handler not in handlers:
            handlers.append(handler)

    def unregister(self, event_type: EventName, handler: Handler) -> bool:
        """Unregister a handler and return whether it was registered."""
        event_name = str(event_type)
        handlers = self._handlers.get(event_name)
        if handlers is None or handler not in handlers:
            return False

        handlers.remove(handler)
        if not handlers:
            del self._handlers[event_name]
        return True

    def dispatch(self, event: TraceEvent) -> None:
        """Synchronously dispatch to matching synchronous handlers.

        Async handlers are rejected before any handler runs. Use
        :meth:`dispatch_async` when the registry contains asynchronous
        handlers.
        """
        handlers = self._matching_handlers(event)
        if any(inspect.iscoroutinefunction(handler) for handler in handlers):
            raise RuntimeError(
                "dispatch() cannot execute asynchronous handlers; use dispatch_async()"
            )

        failures: list[Exception] = []
        for handler in handlers:
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    result.close() if inspect.iscoroutine(result) else None
                    raise RuntimeError(
                        "dispatch() received an awaitable handler result; use dispatch_async()"
                    )
            except Exception as exc:
                failures.append(exc)
        self._raise_failures(failures)

    async def dispatch_async(self, event: TraceEvent) -> None:
        """Dispatch to matching handlers, awaiting awaitable results in order."""
        failures: list[Exception] = []
        for handler in self._matching_handlers(event):
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                failures.append(exc)
        self._raise_failures(failures)

    def _matching_handlers(self, event: TraceEvent) -> tuple[Handler, ...]:
        return tuple(self._handlers.get(event.event_type, ()))

    @staticmethod
    def _raise_failures(failures: list[Exception]) -> None:
        if failures:
            raise ExceptionGroup("event handler failures", failures)
