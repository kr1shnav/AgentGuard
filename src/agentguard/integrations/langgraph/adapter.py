"""LangGraph adapter using the public ``stream`` and ``astream`` methods."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.lifecycle import start_run
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.integrations.capabilities import AdapterCapability
from agentguard.integrations.exceptions import (
    AdapterError,
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
)
from agentguard.integrations.langgraph.normalizer import (
    SUPPORTED_STREAM_MODES,
    normalize_multi_mode_item,
    normalize_stream_item,
)
from agentguard.integrations.persistence import (
    AnyTracingService,
    Completion,
    Steps,
    adrive,
    check_service,
    create_run_writer,
    drive,
)
from agentguard.integrations.serialization import describe_error


class LangGraphAdapter:
    """Observe a caller-provided compiled graph through public stream methods.

    The graph is not imported or constructed by this class. ``consume`` invokes
    the documented ``stream``/``astream`` method with caller-provided input.
    """

    framework_name = "langgraph"
    framework_version = "0.6.11"
    supported_langgraph_version = "0.6.11"
    supported_capabilities = frozenset(
        {
            AdapterCapability.RUN_LIFECYCLE,
            AdapterCapability.STEP_EVENTS,
            AdapterCapability.AGENT_MESSAGES,
            AdapterCapability.STREAMING_EVENTS,
        }
    )

    def __init__(self, tracing_service: AnyTracingService) -> None:
        check_service(tracing_service)
        self._service = tracing_service
        self._config: dict[str, Any] = {}
        self._closed = False

    def start(self, *, config: Mapping[str, Any] | None = None) -> None:
        self._config = dict(config or {})
        self._closed = False
        modes = self._config.get("stream_mode", "updates")
        requested = {modes} if isinstance(modes, str) else set(modes)
        unsupported = requested - SUPPORTED_STREAM_MODES
        if unsupported:
            raise AdapterError(f"unsupported LangGraph stream modes: {sorted(unsupported)}")

    def observe(self, execution: Any, *, run_id: UUID | None = None) -> "LangGraphObservation":
        if self._closed:
            raise AdapterError("LangGraphAdapter is closed")
        if run_id is None:
            raise AdapterError("run_id is required; the adapter will not fabricate one")
        return LangGraphObservation(self, self._service, execution, run_id, dict(self._config))

    def normalize(
        self,
        source_event: Any,
        *,
        run_id: UUID,
        stream_mode: str | list[str] | tuple[str, ...] | None = None,
    ) -> TraceEvent:
        """Normalize a raw stream item using the selected stream mode."""
        mode = stream_mode or self._config.get("stream_mode", "updates")
        if isinstance(mode, (list, tuple)):
            return normalize_multi_mode_item(source_event, run_id=run_id)
        if not isinstance(mode, str):
            raise AdapterError("stream mode must be a string or sequence of strings")
        return normalize_stream_item(mode, source_event, run_id=run_id)

    def close(self) -> None:
        self._closed = True

    @staticmethod
    def check_optional_dependency() -> None:
        """Validate the optional LangGraph package and tested compatibility."""
        try:
            importlib.import_module("langgraph")
        except ImportError as exc:
            raise MissingOptionalDependencyError(
                "LangGraph is not installed; install agentguard[langgraph]"
            ) from exc
        try:
            installed_version = importlib.metadata.version("langgraph")
        except importlib.metadata.PackageNotFoundError as exc:
            raise MissingOptionalDependencyError(
                "LangGraph metadata is unavailable; reinstall agentguard[langgraph]"
            ) from exc
        if installed_version != LangGraphAdapter.supported_langgraph_version:
            raise UnsupportedFrameworkVersionError(
                "unsupported LangGraph version "
                f"{installed_version!r}; supported version is "
                f"{LangGraphAdapter.supported_langgraph_version}"
            )


class LangGraphObservation:
    """Synchronous/asynchronous lifecycle handle for one graph run."""

    def __init__(
        self,
        adapter: LangGraphAdapter,
        service: AnyTracingService,
        graph: Any,
        run_id: UUID,
        config: dict[str, Any],
    ) -> None:
        self._adapter = adapter
        self._writer = create_run_writer(service, run_id)
        self._graph = graph
        self._run_id = run_id
        self._config = config
        self._run: AgentRun | None = None
        self._active = False
        self._completion: Completion | None = None
        self._closed = False
        self._started = 0.0
        self._state_lock = threading.RLock()

    @property
    def active(self) -> bool:
        with self._state_lock:
            return self._active

    @property
    def recorded_run(self) -> AgentRun | None:
        """Return the run as it was last written, or ``None`` before the start."""
        return self._run

    def consume(self, input: Any, *, stream_mode: str | list[str] | None = None) -> Any:
        """Consume ``graph.stream`` and return the graph's final stream item."""
        mode = stream_mode or self._config.get("stream_mode", "updates")
        stream = None
        primary_error: BaseException | None = None
        try:
            drive(self._begin())
            stream = self._stream(input, mode)
            last = None
            for item in stream:
                if self._closed:
                    break
                last = drive(self._record_item(item, mode))
            drive(self._finish_success())
            return last
        except BaseException as error:
            primary_error = error
            try:
                drive(self._finish_failure(error))
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        finally:
            try:
                self._close_stream(stream)
            except BaseException as cleanup_error:
                if primary_error is not None:
                    raise primary_error from cleanup_error
                raise

    async def aconsume(self, input: Any, *, stream_mode: str | list[str] | None = None) -> Any:
        """Consume ``graph.astream`` without background tasks or threads."""
        mode = stream_mode or self._config.get("stream_mode", "updates")
        stream = None
        primary_error: BaseException | None = None
        try:
            await adrive(self._begin())
            stream = self._astream(input, mode)
            last = None
            async for item in stream:
                if self._closed:
                    break
                last = await adrive(self._record_item(item, mode))
            await adrive(self._finish_success())
            return last
        except asyncio.CancelledError as error:
            primary_error = error
            try:
                await adrive(self._finish_cancelled())
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        except BaseException as error:
            primary_error = error
            try:
                await adrive(self._finish_failure(error))
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        finally:
            try:
                await self._aclose_stream(stream)
            except BaseException as cleanup_error:
                if primary_error is not None:
                    raise primary_error from cleanup_error
                raise

    def close(self) -> None:
        """Stop observing. An active run is cancelled; its execution continues."""
        drive(self._close())

    async def aclose(self) -> None:
        """Close like ``close`` without blocking the event loop."""
        await adrive(self._close())

    def _close(self) -> Steps[None]:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        yield from self._end(self._writer.cancel_run)

    def _end(
        self,
        finish: Callable[[AgentRun], AgentRun],
        event_type: EventType | None = None,
        **payload: Any,
    ) -> Steps[None]:
        """Store the final state of an active run, once."""
        with self._state_lock:
            run = self._run
            ending = self._active and run is not None and run.status == RunStatus.RUNNING
            self._active = False
            if ending:
                self._completion = Completion()
            completion = self._completion
        if completion is None:
            return
        if not ending:
            yield from completion.wait()
            return
        try:
            yield from self._write_end(run, finish, event_type, payload)
        finally:
            completion.finish()

    def _write_end(
        self,
        run: AgentRun,
        finish: Callable[[AgentRun], AgentRun],
        event_type: EventType | None,
        payload: dict[str, Any],
    ) -> Steps[None]:
        try:
            self._run = finish(self._timed_run())
            yield from self._require_stored()
        except BaseException:
            # The run can still be ended in another way.
            self._run = run
            self._active = not self._closed
            raise
        if event_type is not None:
            self._writer.record_event(self._lifecycle_event(event_type, **payload))
            yield from self._require_stored()

    def _require_stored(self) -> Steps[None]:
        """Finish the writes made so far, and raise the first failure."""
        failures = yield from self._writer.settle()
        if failures:
            raise failures[0]

    def _begin(self) -> Steps[None]:
        with self._state_lock:
            if self._closed:
                raise AdapterError("observation is closed")
            if self._active:
                raise AdapterError("observation is already active")
            if self._run is not None:
                raise AdapterError("an observation handle cannot be reused")
            run = AgentRun(
                id=self._run_id,
                agent_name=str(self._config.get("agent_name", "langgraph")),
                metadata={"framework": "langgraph"},
            )
            self._run = start_run(run)
            self._started = time.perf_counter()
            self._active = True
        self._writer.start_run(self._run)
        yield from self._require_stored()
        self._writer.record_event(self._lifecycle_event(EventType.RUN_STARTED))
        yield from self._require_stored()

    def _timed_run(self) -> AgentRun:
        """Return the run with its duration measured by a monotonic clock."""
        assert self._run is not None
        timing = {"duration_seconds": time.perf_counter() - self._started}
        return self._run.model_copy(update={"metadata": {**self._run.metadata, "timing": timing}})

    def _record_item(self, item: Any, mode: str | list[str]) -> Steps[TraceEvent]:
        event = self._adapter.normalize(item, run_id=self._run_id, stream_mode=mode)
        recorded = self._writer.record_event(event)
        yield from self._require_stored()
        return recorded

    def _stream(self, input: Any, mode: str | list[str]) -> Iterator[Any]:
        kwargs = {"stream_mode": mode}
        if "graph_config" in self._config:
            kwargs["config"] = self._config["graph_config"]
        return self._graph.stream(input, **kwargs)

    def _astream(self, input: Any, mode: str | list[str]) -> AsyncIterator[Any]:
        kwargs = {"stream_mode": mode}
        if "graph_config" in self._config:
            kwargs["config"] = self._config["graph_config"]
        return self._graph.astream(input, **kwargs)

    def _finish_success(self) -> Steps[None]:
        yield from self._end(self._writer.complete_run, EventType.RUN_COMPLETED)

    def _finish_failure(self, error: BaseException) -> Steps[None]:
        # The message can contain content, which cannot be excluded here.
        description = describe_error(error, capture_message=False)
        yield from self._end(self._writer.fail_run, EventType.RUN_FAILED, error=description)

    def _finish_cancelled(self) -> Steps[None]:
        yield from self._end(self._writer.cancel_run)

    @staticmethod
    def _close_stream(stream: Any) -> None:
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    @staticmethod
    async def _aclose_stream(stream: Any) -> None:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            result = aclose()
            if hasattr(result, "__await__"):
                await result

    def _lifecycle_event(self, event_type: EventType, **payload: Any) -> TraceEvent:
        return TraceEvent(
            run_id=self._run_id,
            sequence=0,
            event_type=event_type,
            timestamp=datetime.now(timezone.utc),
            payload={"framework": "langgraph", **payload},
        )


__all__ = ["LangGraphAdapter", "LangGraphObservation"]
