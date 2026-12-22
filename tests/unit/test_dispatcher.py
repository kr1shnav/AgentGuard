import asyncio
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from agentguard.core import EventType
from agentguard.core.models import TraceEvent
from agentguard.tracing import EventDispatcher

UTC = timezone.utc


def make_event(event_type: str | EventType = EventType.RUN_STARTED) -> TraceEvent:
    return TraceEvent(
        run_id=uuid4(),
        sequence=0,
        event_type=event_type,
        timestamp=datetime.now(UTC),
    )


def test_register_and_unregister_handlers() -> None:
    dispatcher = EventDispatcher()
    received: list[TraceEvent] = []

    def handler(event: TraceEvent) -> None:
        received.append(event)

    dispatcher.register(EventType.RUN_STARTED, handler)
    dispatcher.dispatch(make_event())
    assert len(received) == 1
    assert dispatcher.unregister(EventType.RUN_STARTED, handler) is True
    assert dispatcher.unregister(EventType.RUN_STARTED, handler) is False
    dispatcher.dispatch(make_event())
    assert len(received) == 1


def test_duplicate_registration_runs_handler_once() -> None:
    dispatcher = EventDispatcher()
    calls: list[str] = []

    def handler(_: TraceEvent) -> None:
        calls.append("called")

    dispatcher.register("custom.event", handler)
    dispatcher.register("custom.event", handler)
    dispatcher.dispatch(make_event("custom.event"))
    assert calls == ["called"]


def test_multiple_handlers_are_filtered_and_run_in_registration_order() -> None:
    dispatcher = EventDispatcher()
    calls: list[str] = []

    dispatcher.register(EventType.RUN_STARTED, lambda _: calls.append("first"))
    dispatcher.register(EventType.RUN_STARTED, lambda _: calls.append("second"))
    dispatcher.register(EventType.RUN_COMPLETED, lambda _: calls.append("wrong"))

    dispatcher.dispatch(make_event(EventType.RUN_STARTED))
    assert calls == ["first", "second"]


def test_empty_registry_is_a_no_op() -> None:
    dispatcher = EventDispatcher()
    dispatcher.dispatch(make_event())
    asyncio.run(dispatcher.dispatch_async(make_event()))


def test_async_dispatch_supports_sync_and_async_handlers_in_order() -> None:
    dispatcher = EventDispatcher()
    calls: list[str] = []

    def sync_handler(_: TraceEvent) -> None:
        calls.append("sync")

    async def async_handler(_: TraceEvent) -> None:
        calls.append("async")

    dispatcher.register(EventType.RUN_STARTED, sync_handler)
    dispatcher.register(EventType.RUN_STARTED, async_handler)
    asyncio.run(dispatcher.dispatch_async(make_event()))
    assert calls == ["sync", "async"]


def test_sync_dispatch_rejects_async_handlers_without_running_them() -> None:
    dispatcher = EventDispatcher()
    calls: list[str] = []

    async def handler(_: TraceEvent) -> None:
        calls.append("called")

    dispatcher.register(EventType.RUN_STARTED, handler)
    with pytest.raises(RuntimeError, match="dispatch_async"):
        dispatcher.dispatch(make_event())
    assert calls == []


def test_async_handler_failures_are_reported_after_other_handlers_run() -> None:
    dispatcher = EventDispatcher()
    calls: list[str] = []

    def failing(_: TraceEvent) -> None:
        calls.append("failing")
        raise ValueError("handler problem")

    async def succeeding(_: TraceEvent) -> None:
        calls.append("succeeding")

    dispatcher.register(EventType.RUN_STARTED, failing)
    dispatcher.register(EventType.RUN_STARTED, succeeding)
    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(dispatcher.dispatch_async(make_event()))

    assert calls == ["failing", "succeeding"]
    assert len(raised.value.exceptions) == 1
    assert isinstance(raised.value.exceptions[0], ValueError)
    assert str(raised.value.exceptions[0]) == "handler problem"


def test_sync_handler_failures_are_reported_after_other_handlers_run() -> None:
    dispatcher = EventDispatcher()
    calls: list[str] = []

    def failing(_: TraceEvent) -> None:
        calls.append("failing")
        raise LookupError("missing")

    def succeeding(_: TraceEvent) -> None:
        calls.append("succeeding")

    dispatcher.register(EventType.RUN_STARTED, failing)
    dispatcher.register(EventType.RUN_STARTED, succeeding)
    with pytest.raises(ExceptionGroup) as raised:
        dispatcher.dispatch(make_event())

    assert calls == ["failing", "succeeding"]
    assert isinstance(raised.value.exceptions[0], LookupError)
