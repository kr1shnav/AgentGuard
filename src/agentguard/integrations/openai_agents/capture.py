"""Capture of one SDK run from ``RunHooks`` and a ``TracingProcessor``.

Spans provide structure and failures; hooks provide the content of model calls
and replace spans which are not delivered. This module imports the SDK.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from agents import ComputerTool, RunHooks
from agents.lifecycle import RunHooksBase
from agents.tracing import (
    Span,
    TracingProcessor,
    add_trace_processor,
    get_current_span,
    get_trace_processors,
    remove_trace_processor,
)

from agentguard.integrations.openai_agents.events import (
    MISSING,
    AgentsEvent,
    Mechanism,
    Phase,
    StepError,
    StepKind,
)
from agentguard.integrations.serialization import type_name

# The captures observing the current context, outermost first.
_CAPTURES: ContextVar[tuple[RunCapture, ...]] = ContextVar("agentguard_openai_agents", default=())

_SPAN_KINDS = {
    "agent": StepKind.AGENT,
    "function": StepKind.TOOL,
    "generation": StepKind.LLM,
    "response": StepKind.LLM,
    "handoff": StepKind.HANDOFF,
    "guardrail": StepKind.GUARDRAIL,
    "mcp_tools": StepKind.MCP_TOOLS,
}
_SKIPPED_SPANS = frozenset({"task", "turn"})
# Spans beyond which a model call does not belong to the turn that started it.
_CALL_BOUNDARIES = frozenset({StepKind.AGENT, StepKind.TOOL, StepKind.GUARDRAIL})
# Parents of ended spans, for work which outlives its span.
_MAX_ENDED_SPANS = 4096


@dataclass(frozen=True, slots=True)
class OpenStep:
    """A step which has started but not ended."""

    source_id: str
    name: str | None
    kind: StepKind


@dataclass(slots=True)
class _Node:
    """An open span. ``source_id`` is the nearest recorded step, or its own."""

    kind: StepKind | None
    source_id: str | None
    parent: _Node | None
    span_id: str
    agent: str | None
    started: AgentsEvent | None = None
    call: _ModelCall | None = None
    tool_call_id: str | None = None
    input: Any = MISSING
    output: Any = MISSING
    returned: bool = False


@dataclass(slots=True)
class _ModelCall:
    """The open model call of the observed run, reported by hooks."""

    started: AgentsEvent
    node: _Node | None
    model: str | None = None
    error: StepError | None = None


@dataclass(slots=True)
class _HookTool:
    """An open tool call without a span."""

    started: AgentsEvent
    tool_id: int


@dataclass(slots=True)
class _HookState:
    """Steps recorded from hooks because no span was found for them."""

    agent: AgentsEvent | None = None
    agent_open: bool = False
    tools: list[_HookTool] = field(default_factory=list)


class RunCapture:
    """Join the hooks and spans of one ``Runner`` call into ``AgentsEvent`` records.

    ``sink`` receives the records and ``on_failure`` every exception raised while
    observing, including those of ``sink``. Neither can affect the observed run.
    """

    def __init__(
        self,
        sink: Callable[[AgentsEvent], None],
        on_failure: Callable[[Exception], None],
    ) -> None:
        self._sink = sink
        self._on_failure = on_failure
        self._processor = _Processor(self)
        self._registered = False
        self._final_output_seen = False
        # Guards the tables below; never held while calling foreign code.
        self._lock = threading.Lock()
        self._nodes: dict[str, _Node] = {}
        self._ended: OrderedDict[str, str | None] = OrderedDict()
        self._open: dict[str, OpenStep] = {}
        self._call: _ModelCall | None = None
        self._hooked = _HookState()
        self._counter = 0

    @property
    def final_output_seen(self) -> bool:
        """Return whether an agent of the observed run produced a final output."""
        return self._final_output_seen

    def open_steps(self) -> tuple[OpenStep, ...]:
        """Return the steps without an end, in the order they started."""
        with self._lock:
            return tuple(self._open.values())

    def hooks(self, user_hooks: Any = None) -> Any:
        """Return hooks which observe the run and delegate to ``user_hooks``."""
        if user_hooks is not None and not isinstance(user_hooks, RunHooksBase):
            return user_hooks  # The SDK rejects these with its own error.
        return _ComposedHooks(self, user_hooks if user_hooks is not None else RunHooks())

    @contextmanager
    def attached(self) -> Iterator[None]:
        """Observe the spans of everything started within the context.

        Work started here is observed until ``detach()``, even after the exit.
        """
        if not self._registered:
            try:
                add_trace_processor(self._processor)
                self._registered = True
            except Exception as error:
                self._fail(error)
        token = _CAPTURES.set((*_CAPTURES.get(), self))
        try:
            yield
        finally:
            _CAPTURES.reset(token)

    def detach(self) -> None:
        """Stop receiving spans. Calling this again has no effect."""
        if not self._registered:
            return
        self._registered = False
        self._processor.capture = None
        try:
            remove_trace_processor(self._processor)
        except NotImplementedError:
            pass  # A custom provider keeps the processor, which is now inert.
        except Exception as error:
            self._fail(error)

    def processor_lost(self) -> bool:
        """Return whether the application removed the processor during the run."""
        if not self._registered:
            return False
        try:
            return not any(item is self._processor for item in get_trace_processors())
        except Exception:
            return False  # A custom provider may not support inspection.

    # Spans

    def _span_started(self, span: Span[Any]) -> None:
        data = span.span_data
        signal = data.type
        span_id, parent_id, trace_id = span.span_id, span.parent_id, span.trace_id
        kind = None if signal in _SKIPPED_SPANS else _SPAN_KINDS.get(signal, StepKind.CUSTOM)
        content = _span_content(signal, data)
        timestamp = _timestamp(span.started_at)
        with self._lock:
            parent = self._nodes.get(parent_id) if parent_id else None
            parent_source = parent.source_id if parent else self._ended.get(parent_id or "")
            agent = parent.agent if parent else None
            if kind is StepKind.AGENT:
                agent = content.get("name")
            node = _Node(kind, parent_source, parent, span_id, agent)
            self._nodes[span_id] = node
            if kind is None:
                return
            if kind is StepKind.LLM and (call := self._call_of(parent)) is not None:
                node.call = call
                node.source_id = call.started.source_id
                # A retry starts over: only the last attempt decides.
                call.error = None
                call.model = content.get("model") or call.model
                return
            node.source_id = span_id
            node.started = event = AgentsEvent(
                phase=Phase.STARTED,
                kind=kind,
                source_id=span_id,
                timestamp=timestamp,
                mechanism=Mechanism.SPAN,
                signal=signal,
                parent_source_id=parent_source,
                span_id=span_id,
                parent_span_id=parent_id,
                trace_id=trace_id,
                agent=agent if kind in (StepKind.LLM, StepKind.TOOL) else None,
                # The other fields are known only at the end.
                **{key: content[key] for key in ("name", "input", "from_agent") if key in content},
            )
            self._add_open(event)
        self._emit(event)

    def _tool_call_id(self, span: Span[Any], call_id: str) -> None:
        span_id = span.span_id
        with self._lock:
            node = self._nodes.get(span_id)
            if node is not None:
                node.tool_call_id = call_id

    def _span_ended(self, span: Span[Any]) -> None:
        span_id = span.span_id
        error = _span_error(span.error)
        timestamp = _timestamp(span.ended_at)
        data = span.span_data
        content = _span_content(data.type, data)
        events: list[AgentsEvent] = []
        with self._lock:
            node = self._nodes.pop(span_id, None)
            if node is None:
                return
            self._ended[span_id] = node.source_id
            if len(self._ended) > _MAX_ENDED_SPANS:
                self._ended.popitem(last=False)
            if node.call is not None:
                node.call.error = error
                node.call.model = content.get("model") or node.call.model
                return
            if node.started is None:
                return
            if node.kind is StepKind.AGENT and error is not None:
                events.extend(self._fail_call(node, timestamp))
            events.append(_ended_event(node, content, error, timestamp))
            self._open.pop(node.started.source_id, None)
        for event in events:
            self._emit(event)

    def _call_of(self, node: _Node | None) -> _ModelCall | None:
        """Return the open model call to which a model span below ``node`` belongs."""
        call = self._call
        while call is not None and node is not None:
            if node is call.node:
                return call
            if node.kind in _CALL_BOUNDARIES:
                return None
            node = node.parent
        return None

    def _fail_call(self, agent: _Node, timestamp: datetime) -> Iterator[AgentsEvent]:
        """End the open model call of a failed agent if its last attempt failed.

        A call which was cancelled while waiting to retry leaves an errored span,
        too, but no error on the agent; it remains open.
        """
        call = self._call
        if call is None or call.error is None or _nearest(call.node, StepKind.AGENT) is not agent:
            return
        self._call = None
        self._open.pop(call.started.source_id, None)
        yield replace(
            call.started,
            phase=Phase.FAILED,
            timestamp=timestamp,
            name=call.model,
            model=call.model,
            input=MISSING,
            error=call.error,
        )

    # Hooks

    def _agent_started(self, agent: Any) -> None:
        span_id, trace_id = _current_span()
        name = agent.name
        with self._lock:
            if _nearest(self._nodes.get(span_id or ""), StepKind.AGENT) is not None:
                return
            event = self._hook_event(
                StepKind.AGENT, "on_agent_start", None, trace_id, name=name, parent_source_id=None
            )
            self._hooked.agent = event
            self._hooked.agent_open = True
            self._add_open(event)
        self._emit(event)

    def _agent_ended(self, output: Any) -> None:
        self._final_output_seen = True
        span_id, _ = _current_span()
        with self._lock:
            node = _nearest(self._nodes.get(span_id or ""), StepKind.AGENT)
            if node is not None:
                node.output = output
                return
            event = self._end_hook_agent("on_agent_end", output)
        if event is not None:
            self._emit(event)

    def _handed_off(self, from_agent: Any, to_agent: Any) -> None:
        span_id, trace_id = _current_span()
        names = {"from_agent": from_agent.name, "to_agent": to_agent.name}
        with self._lock:
            node = self._nodes.get(span_id or "")
            if node is not None and node.kind is StepKind.HANDOFF:
                return
            handoff = self._hook_event(
                StepKind.HANDOFF, "on_handoff", node, trace_id, name=names["to_agent"], **names
            )
            handoff = replace(handoff, phase=Phase.COMPLETED)
            ended = self._end_hook_agent("on_handoff")
        self._emit(handoff)
        if ended is not None:
            self._emit(ended)

    def _llm_started(self, agent: Any, instructions: Any, items: Any) -> None:
        span_id, trace_id = _current_span()
        name = agent.name
        with self._lock:
            node = self._nodes.get(span_id or "")
            event = self._hook_event(
                StepKind.LLM,
                "on_llm_start",
                node,
                trace_id,
                agent=name,
                input={"instructions": instructions, "input": items},
            )
            self._call = _ModelCall(event, node)
            self._add_open(event)
        self._emit(event)

    def _llm_ended(self, response: Any) -> None:
        output, usage = response.output, _usage(response.usage)
        with self._lock:
            call, self._call = self._call, None
            if call is None:
                return
            self._open.pop(call.started.source_id, None)
        self._emit(
            replace(
                call.started,
                phase=Phase.COMPLETED,
                timestamp=_now(),
                signal="on_llm_end",
                name=call.model,
                model=call.model,
                input=MISSING,
                output=output,
                usage=usage,
            )
        )

    def _tool_started(self, context: Any, agent: Any, tool: Any) -> None:
        span_id, trace_id = _current_span()
        call_id = getattr(context, "tool_call_id", None)
        arguments = getattr(context, "tool_arguments", MISSING)
        agent_name, tool_name = agent.name, tool.name
        with self._lock:
            node = self._nodes.get(span_id or "")
            if node is not None and node.kind is StepKind.TOOL:
                node.tool_call_id = node.tool_call_id or call_id
                node.input = arguments
                return
            event = self._hook_event(
                StepKind.TOOL,
                "on_tool_start",
                node,
                trace_id,
                name=tool_name,
                agent=agent_name,
                tool_call_id=call_id,
                input=arguments,
            )
            self._hooked.tools.append(_HookTool(event, id(tool)))
            self._add_open(event)
        self._emit(event)

    def _tool_ended(self, context: Any, tool: Any, result: Any) -> None:
        span_id, _ = _current_span()
        call_id = getattr(context, "tool_call_id", None)
        if isinstance(tool, ComputerTool) and isinstance(result, str) and result:
            # A bare base64 screenshot is recognizable as binary only here.
            result = f"data:image/png;base64,{result}"
        with self._lock:
            node = self._nodes.get(span_id or "")
            if node is not None and node.kind is StepKind.TOOL:
                node.output = result
                node.returned = True
                return
            step = self._take_hook_tool(call_id, id(tool))
            if step is None:
                return
            self._open.pop(step.started.source_id, None)
        self._emit(
            replace(
                step.started,
                phase=Phase.COMPLETED,
                timestamp=_now(),
                signal="on_tool_end",
                input=MISSING,
                output=result,
            )
        )

    def _tool_hook_raised(self) -> None:
        """Undo ``handled``: the user's hook failed the call, not the tool."""
        span_id, _ = _current_span()
        with self._lock:
            node = self._nodes.get(span_id or "")
            if node is not None:
                node.returned = False

    def _take_hook_tool(self, call_id: str | None, tool_id: int) -> _HookTool | None:
        # The latest match: an earlier one of the same call has failed unnoticed.
        for step in reversed(self._hooked.tools):
            if step.started.tool_call_id == call_id and (call_id or step.tool_id == tool_id):
                self._hooked.tools.remove(step)
                return step
        return None

    def _hook_event(
        self, kind: StepKind, signal: str, node: _Node | None, trace_id: str | None, **fields: Any
    ) -> AgentsEvent:
        agent = self._hooked.agent
        self._counter += 1
        parent = node.source_id if node else agent.source_id if agent else None
        return AgentsEvent(
            phase=Phase.STARTED,
            kind=kind,
            source_id=f"hook:{self._counter}",
            timestamp=_now(),
            mechanism=Mechanism.HOOK,
            signal=signal,
            parent_span_id=node.span_id if node else None,
            trace_id=trace_id,
            **{"parent_source_id": parent, **fields},
        )

    def _end_hook_agent(self, signal: str, output: Any = MISSING) -> AgentsEvent | None:
        # The agent remains the parent of later steps, such as a retried answer.
        agent = self._hooked.agent
        if agent is None or not self._hooked.agent_open:
            return None
        self._hooked.agent_open = False
        self._open.pop(agent.source_id, None)
        return replace(agent, phase=Phase.COMPLETED, timestamp=_now(), signal=signal, output=output)

    def _add_open(self, event: AgentsEvent) -> None:
        self._open[event.source_id] = OpenStep(event.source_id, event.name, event.kind)

    # Failure isolation

    def _emit(self, event: AgentsEvent) -> None:
        try:
            self._sink(event)
        except Exception as error:
            self._fail(error)

    def _guard(self, method: Callable[..., None], *args: Any) -> None:
        try:
            method(*args)
        except Exception as error:
            self._fail(error)

    def _fail(self, error: Exception) -> None:
        try:
            self._on_failure(error)
        except Exception:
            pass  # Nothing is left to report to, and the user's run comes first.


class _Processor(TracingProcessor):
    """Forward the spans of the capture's own run."""

    def __init__(self, capture: RunCapture) -> None:
        self.capture: RunCapture | None = capture

    def _active(self) -> RunCapture | None:
        capture = self.capture
        return capture if any(item is capture for item in _CAPTURES.get()) else None

    def on_trace_start(self, trace: Any) -> None:
        """Ignore traces, which may contain other runs."""

    def on_trace_end(self, trace: Any) -> None:
        """Ignore traces, which may contain other runs."""

    def on_span_start(self, span: Span[Any]) -> None:
        """Record the start of a step."""
        if (capture := self._active()) is not None:
            capture._guard(capture._span_started, span)

    def on_span_end(self, span: Span[Any]) -> None:
        """Record the end of a step."""
        if (capture := self._active()) is not None:
            capture._guard(capture._span_ended, span)

    def on_function_tool_call_id(self, span: Span[Any], call_id: str) -> None:
        """Remember the call ID of a tool; not called by older SDK versions."""
        if (capture := self._active()) is not None:
            capture._guard(capture._tool_call_id, span, call_id)

    def shutdown(self) -> None:
        """Do nothing: records are delivered immediately."""

    def force_flush(self) -> None:
        """Do nothing: records are delivered immediately."""


class _ComposedHooks(RunHooks[Any]):
    """Observe a run around the user's hooks, whose exceptions propagate.

    The user's hook runs first at a start, so that a step it rejects is not
    recorded, and last at an end, so that its failure does not hide the end.
    """

    def __init__(self, capture: RunCapture, user: Any) -> None:
        self._capture = capture
        self._user = user

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        await self._user.on_agent_start(context, agent)
        self._capture._guard(self._capture._agent_started, agent)

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        self._capture._guard(self._capture._agent_ended, output)
        await self._user.on_agent_end(context, agent, output)

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        self._capture._guard(self._capture._handed_off, from_agent, to_agent)
        await self._user.on_handoff(context=context, from_agent=from_agent, to_agent=to_agent)

    async def on_llm_start(
        self, context: Any, agent: Any, system_prompt: Any, input_items: Any
    ) -> None:
        await self._user.on_llm_start(context, agent, system_prompt, input_items)
        self._capture._guard(self._capture._llm_started, agent, system_prompt, input_items)

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        self._capture._guard(self._capture._llm_ended, response)
        await self._user.on_llm_end(context, agent, response)

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        await self._user.on_tool_start(context, agent, tool)
        self._capture._guard(self._capture._tool_started, context, agent, tool)

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        self._capture._guard(self._capture._tool_ended, context, tool, result)
        try:
            await self._user.on_tool_end(context, agent, tool, result)
        except BaseException:
            self._capture._guard(self._capture._tool_hook_raised)
            raise


def _nearest(node: _Node | None, kind: StepKind) -> _Node | None:
    while node is not None and node.kind is not kind:
        node = node.parent
    return node


def _ended_event(
    node: _Node, content: dict[str, Any], error: StepError | None, timestamp: datetime
) -> AgentsEvent:
    assert node.started is not None
    fields = dict(content)
    if node.input is not MISSING:
        fields["input"] = node.input
    elif node.started.input is not MISSING:
        fields.pop("input", None)  # Already recorded at the start.
    if node.output is not MISSING:
        fields["output"] = node.output
    return replace(
        node.started,
        **{
            "input": MISSING,
            **fields,
            # A tripped guardrail has done its work.
            "phase": Phase.FAILED if error and not content.get("triggered") else Phase.COMPLETED,
            "timestamp": timestamp,
            "error": error,
            "tool_call_id": node.tool_call_id,
            # Without hooks, an output shows that the call returned despite the error.
            "handled": node.kind is StepKind.TOOL
            and error is not None
            and (node.returned or "output" in content),
        },
    )


def _span_content(signal: str, data: Any) -> dict[str, Any]:
    """Read the fields of an ``AgentsEvent`` which span data of a type provides."""
    if signal == "agent":
        return {
            "name": data.name,
            "tools": data.tools,
            "handoffs": data.handoffs,
            "output_type": data.output_type,
        }
    if signal == "function":
        return {"name": data.name, **_present(input=data.input, output=data.output)}
    if signal == "generation":
        return {
            "name": data.model,
            "model": data.model,
            "usage": _usage(data.usage),
            **_present(input=data.input, output=data.output),
        }
    if signal == "response":
        return _response_content(data)
    if signal == "handoff":
        return {
            "name": data.to_agent,
            "from_agent": data.from_agent,
            "to_agent": data.to_agent,
        }
    if signal == "guardrail":
        return {"name": data.name, "triggered": data.triggered}
    if signal == "mcp_tools":
        return {"name": data.server, **_present(output=data.result)}
    if signal == "custom":
        return {"name": data.name, **_present(output=data.data or None)}
    # Only the type of other spans is known to be safe; some hold raw audio.
    return {"name": signal}


def _response_content(data: Any) -> dict[str, Any]:
    response = data.response
    model = getattr(response, "model", None)
    instructions = getattr(response, "instructions", None)
    items = data.input
    if items is not None and instructions is not None:
        items = {"instructions": instructions, "input": items}
    return {
        "name": model,
        "model": model,
        "usage": _usage(data.usage or getattr(response, "usage", None)),
        **_present(input=items, output=getattr(response, "output", None)),
    }


def _present(**fields: Any) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


def _usage(usage: Any) -> dict[str, Any] | None:
    """Return the token counts, or ``None`` if the model did not report any."""
    if usage is None:
        return None
    names = ("requests", "input_tokens", "output_tokens", "total_tokens")
    details = ("input_tokens_details", "output_tokens_details")
    read = usage.get if isinstance(usage, dict) else lambda name: getattr(usage, name, None)
    counts = {name: read(name) for name in (*names, *details)}
    return counts if any(counts[name] for name in names[1:]) else None


def _span_error(error: Any) -> StepError | None:
    """Describe a ``SpanError``: a message with optional data, not an exception."""
    if error is None:
        return None
    if not isinstance(error, dict):
        return StepError(type_name(error))
    data = error.get("data")
    data = data if isinstance(data, dict) else {}
    parts = [error.get("message"), data.get("error") or data.get("message")]
    name = data.get("name")
    return StepError(
        name if isinstance(name, str) else "SpanError",
        ": ".join(part for part in parts if isinstance(part, str)) or None,
    )


def _current_span() -> tuple[str | None, str | None]:
    """Return the IDs of the current span and its trace, unless tracing is disabled."""
    span = get_current_span()
    if span is None or span.span_id == "no-op":
        return None, None
    return span.span_id, span.trace_id


def _timestamp(value: Any) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return _now()


def _now() -> datetime:
    return datetime.now(timezone.utc)
