"""Output and tool calls of a run, derived from its events by their structure.

Spans contain no inputs and outputs. This is for those who need them, such as
tests, and keeps the content of the tool calls and of the result in memory.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from agentguard.core.enums import EventType, RunStatus
from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability.trace import (
    IssueCode,
    RunTrace,
    Span,
    SpanKind,
    SpanStatus,
    TraceBuilder,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Recorded(_Frozen):
    """A recorded value. It can be ``None``, unlike a value which was not recorded."""

    value: Any = None

    @property
    def text(self) -> str | None:
        """Return the text of the value, if it is a text or has the form of a message."""
        return _text(self.value)


class ToolCallSource(StrEnum):
    """Where a tool call was found: a span of its own, or messages in a step's output."""

    SPAN = "span"
    MESSAGE = "message"


class ToolCallRecord(_Frozen):
    """One tool call. Arguments in the form of a JSON object text are decoded."""

    name: str | None
    arguments: Recorded | None = None
    output: Recorded | None = None
    status: SpanStatus
    agent: str | None = None
    sequence: int
    span_id: UUID
    source: ToolCallSource = ToolCallSource.SPAN


class RunContent(_Frozen):
    """Output and tool calls of a run.

    ``output`` is ``None`` if it was not recorded or the run did not complete.
    ``tool_calls`` are in the order in which they started, or were requested if
    they were found in messages.

    The other fields tell what the absence of a record means. ``is_whole``: the
    run ended, and nothing indicates that its adapter missed an event.
    ``steps_complete``: every step was observed from its start, so what happened
    inside is known too. ``tool_calls_complete``: there were no other tool calls.
    """

    output: Recorded | None = None
    tool_calls: tuple[ToolCallRecord, ...] = ()
    is_whole: bool = False
    steps_complete: bool = False
    tool_calls_complete: bool = False


_STEP_ENDS = (EventType.STEP_COMPLETED, EventType.LLM_COMPLETED, EventType.TOOL_COMPLETED)
_TOOL_EVENTS = (EventType.TOOL_STARTED, EventType.TOOL_COMPLETED, EventType.TOOL_FAILED)
# A step of these kinds can contain tool calls.
_CONTAINERS = (SpanKind.AGENT, SpanKind.STEP)
_NOT_OUTPUT = (SpanKind.GUARDRAIL, SpanKind.HANDOFF)
# The only key of an update which says that the execution waits for input.
INTERRUPT_KEY = "__interrupt__"
_INPUT_AUTHORS = ("human", "user")
# Roles, and types of messages without a role, whose content can be an answer.
_ANSWER_AUTHORS = ("assistant", "ai", "AIMessageChunk", "message", "tool")


class ContentBuilder:
    """Collect the content of events added in sequence order."""

    def __init__(self) -> None:
        self._started: set[UUID] = set()
        self._ended: set[UUID] = set()
        self._outputs: dict[UUID, Recorded | None] = {}  # Of steps without a parent.
        self._run_output: Recorded | None = None
        self._interrupted = False
        self._arguments: dict[UUID, Recorded] = {}
        self._results: dict[UUID, Recorded] = {}
        self._messages: list[tuple[int, UUID, Mapping[str, Any]]] = []
        self._hosted_tools = False

    def add(self, event: TraceEvent) -> None:
        """Add the next event of the run."""
        payload, kind = event.payload, event.event_type
        span_id = event.step_id or event.id
        if kind == EventType.RUN_COMPLETED:
            self._run_output = _recorded(payload, "output")
            self._interrupted |= payload.get("interrupted") is True
        elif kind in _TOOL_EVENTS:
            self._add_tool(span_id, kind, payload)
        elif kind == EventType.STEP_STARTED:
            self._started.add(span_id)
        elif kind == EventType.LLM_COMPLETED:
            self._hosted_tools |= _has_hosted_tool_call(payload.get("output"))
        elif kind == EventType.CUSTOM and _keys(payload.get("update")) == {INTERRUPT_KEY}:
            self._interrupted = True
        if kind in _STEP_ENDS and span_id not in self._ended:
            self._ended.add(span_id)
            output = _step_output(payload)
            if payload.get("parent_step_id") is None:
                self._outputs.pop(span_id, None)
                self._outputs[span_id] = output
            if kind == EventType.STEP_COMPLETED and span_id not in self._started and output:
                self._messages += [
                    (event.sequence, span_id, message) for message in _messages(output.value)
                ]

    def build(self, trace: RunTrace) -> RunContent:
        """Return the content of the events added so far; ``trace`` is derived from the same."""
        is_whole = _is_whole(trace)
        # What happened in a step is unknown if it was only observed when it finished.
        steps_complete = (
            is_whole
            and bool(trace.spans)
            and all(span.started_at for span in trace.spans if span.kind in _CONTAINERS)
        )
        return RunContent(
            output=self._output(trace),
            tool_calls=tuple(self._tool_calls(trace)),
            is_whole=is_whole,
            steps_complete=steps_complete,
            tool_calls_complete=steps_complete and not self._hosted_tools,
        )

    def _add_tool(self, span_id: UUID, kind: str, payload: Mapping[str, Any]) -> None:
        arguments = _recorded(payload, "input")
        if arguments is not None and span_id not in self._arguments:
            self._arguments[span_id] = Recorded(value=_decoded(arguments.value))
        result = _recorded(payload, "output")
        if kind == EventType.TOOL_COMPLETED and result is not None:
            self._results.setdefault(span_id, _tool_output(result))

    def _output(self, trace: RunTrace) -> Recorded | None:
        if trace.run.status is not RunStatus.COMPLETED:
            return None
        if self._interrupted or any(_waits_for_input(span) for span in trace.spans):
            return None  # The run ended to be continued later.
        if self._run_output is not None:
            return self._run_output
        roots = [span for span in trace.children() if span.kind not in _NOT_OUTPUT]
        containers = [span for span in roots if span.kind in _CONTAINERS]
        agents = [span for span in containers if span.kind is SpanKind.AGENT]
        # A single model or tool call can be the whole run, but is not the result of others.
        candidates = agents or containers or (roots if len(roots) == 1 else [])
        ids = {span.id for span in candidates}
        last = next((span_id for span_id in reversed(self._outputs) if span_id in ids), None)
        return None if last is None else self._outputs[last]

    def _tool_calls(self, trace: RunTrace) -> list[ToolCallRecord]:
        calls = [
            ((span.first_sequence, 0), self._from_span(span))
            for span in trace.spans
            if span.kind is SpanKind.TOOL
        ]
        known = {
            span.attributes.get("tool_call_id")
            for span in trace.spans
            if span.kind is SpanKind.TOOL
        }
        requests: dict[str, tuple[tuple[int, int], Recorded | None]] = {}
        for sequence, span_id, message in self._messages:
            for position, request in enumerate(_items(message.get("tool_calls"))):
                if isinstance(request.get("id"), str):
                    arguments = _recorded(request, "args")
                    if arguments is not None:
                        arguments = Recorded(value=_decoded(arguments.value))
                    requests.setdefault(request["id"], ((sequence, position), arguments))
            call_id = message.get("tool_call_id")
            if message.get("type") != "tool" or not isinstance(call_id, str) or call_id in known:
                continue
            known.add(call_id)  # A step can repeat earlier messages.
            name = message.get("name")
            failed = message.get("status") == "error"
            # Parallel calls finish in any order, but were requested in a known one.
            order, arguments = requests.get(call_id, ((sequence, 0), None))
            call = ToolCallRecord(
                name=name if isinstance(name, str) and name else None,
                arguments=arguments,
                output=None if failed else _recorded(message, "content"),
                status=SpanStatus.FAILED if failed else SpanStatus.COMPLETED,
                sequence=sequence,
                span_id=span_id,
                source=ToolCallSource.MESSAGE,
            )
            calls.append((order, call))
        return [call for _, call in sorted(calls, key=lambda item: item[0])]

    def _from_span(self, span: Span) -> ToolCallRecord:
        return ToolCallRecord(
            name=span.name,
            arguments=self._arguments.get(span.id),
            output=self._results.get(span.id),
            status=span.status,
            agent=span.agent,
            sequence=span.first_sequence,
            span_id=span.id,
        )


def read_run(run: AgentRun, events: Iterable[TraceEvent]) -> tuple[RunTrace, RunContent]:
    """Derive the trace and the content of a run from its events in sequence order."""
    trace_builder, content_builder = TraceBuilder(run), ContentBuilder()
    for event in events:
        trace_builder.add(event)
        content_builder.add(event)
    trace = trace_builder.build()
    return trace, content_builder.build(trace)


def _is_whole(trace: RunTrace) -> bool:
    """Tell whether the run ended and nothing indicates that an event was missed."""
    if trace.run.status in (RunStatus.PENDING, RunStatus.RUNNING):
        return False
    issues = {issue.code for issue in trace.issues}
    # A run without either of these events was traced by hand, and says nothing by it.
    has_one_end = (IssueCode.MISSING_RUN_START in issues) != (IssueCode.MISSING_RUN_END in issues)
    if IssueCode.SEQUENCE_GAP in issues or has_one_end:
        return False
    # An operation can only stay open if something else stopped the run.
    if trace.run.status is RunStatus.COMPLETED and IssueCode.MISSING_END in issues:
        return False
    # Adapters count what they could not record in the metadata of the run.
    observation = trace.run.metadata.get("observation")
    if isinstance(observation, Mapping) and (
        observation.get("anomaly_count")
        or observation.get("failure_count")
        or (trace.run.status is RunStatus.COMPLETED and observation.get("incomplete_steps"))
    ):
        return False
    # An adapter which has to fall back to hooks for these does not see nested executions.
    return not any(
        _keys(source := span.attributes.get("source")) and source.get("mechanism") == "hook"
        for span in trace.spans
        if span.kind in (SpanKind.AGENT, SpanKind.TOOL)
    )


def _waits_for_input(span: Span) -> bool:
    """Tell an interrupt from other uses of exceptions for control flow."""
    error = span.error.type if span.error else None
    return span.status is SpanStatus.INTERRUPTED and "Interrupt" in (error or "")


def _has_hosted_tool_call(output: Any) -> bool:
    """Tell whether a model response has calls of tools that the provider executed."""
    return isinstance(output, list) and any(
        isinstance(kind := item.get("type"), str)
        and kind.endswith("_call")
        and kind != "function_call"
        for item in _items(output)
    )


def _keys(value: Any) -> set[Any]:
    return set(value) if isinstance(value, Mapping) else set()


def _recorded(payload: Mapping[str, Any], key: str) -> Recorded | None:
    return Recorded(value=payload[key]) if key in payload else None


def _step_output(payload: Mapping[str, Any]) -> Recorded | None:
    """Return the output of a step; ``update`` has outputs by the name of the step."""
    if "output" in payload:
        return Recorded(value=payload["output"])
    update, name = payload.get("update"), payload.get("name")
    if isinstance(update, Mapping) and isinstance(name, str) and update.get(name) is not None:
        return Recorded(value=update[name])
    return None


def _decoded(arguments: Any) -> Any:
    """Decode the text of a JSON object, the form in which some models give arguments."""
    if isinstance(arguments, str):
        try:
            value = json.loads(arguments)
        except (ValueError, RecursionError):
            return arguments
        if isinstance(value, dict):
            return value
    return arguments


def _tool_output(result: Recorded) -> Recorded:
    value = result.value
    if isinstance(value, Mapping) and value.get("type") == "tool" and "content" in value:
        return Recorded(value=value["content"])
    return result


def _items(value: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
    elif isinstance(value, list):
        yield from (item for item in value if isinstance(item, Mapping))


def _messages(output: Any) -> Iterator[Mapping[str, Any]]:
    """Yield the messages of a step's output, which can be a list of updates.

    Tool messages before the last input are the history of earlier runs.
    """
    for update in _items(output):
        messages = list(_items(update.get("messages")))
        inputs = [
            number for number, message in enumerate(messages) if _author(message) in _INPUT_AUTHORS
        ]
        yield from messages[inputs[-1] + 1 if inputs else 0 :]


def _text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # The items of a model response; those which are not messages have no text.
        messages = [item for item in value if _is_message(item)]
        return _message_text(messages[-1]) if messages else None
    if not isinstance(value, Mapping):
        return None
    if _is_message(value):
        return _message_text(value)
    if isinstance(value.get("messages"), (list, Mapping)):
        messages = list(_items(value["messages"]))
        return _message_text(messages[-1]) if messages and _is_message(messages[-1]) else None
    generations = value.get("generations")
    if isinstance(generations, list) and len(generations) == 1:
        first = generations[0]
        if isinstance(first, list) and len(first) == 1 and isinstance(first[0], Mapping):
            text = first[0].get("text")
            return text if isinstance(text, str) else _text(first[0])
    return None


def _author(message: Mapping[str, Any]) -> str | None:
    author = message.get("role", message.get("type"))
    return author if isinstance(author, str) else None


def _is_message(value: Any) -> bool:
    """Tell answers from other messages, and from data which happens to have a ``content``."""
    return isinstance(value, Mapping) and "content" in value and _author(value) in _ANSWER_AUTHORS


def _message_text(message: Mapping[str, Any]) -> str | None:
    content = message["content"]
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts = [
        part if isinstance(part, str) else part.get("text")
        for part in content
        if isinstance(part, (str, Mapping))
    ]
    texts = [part for part in parts if isinstance(part, str)]
    return "".join(texts) if texts else None


__all__ = [
    "ContentBuilder",
    "Recorded",
    "RunContent",
    "ToolCallRecord",
    "ToolCallSource",
    "read_run",
]
