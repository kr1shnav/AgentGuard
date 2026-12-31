"""Built-in assertions.

Each decides from what was recorded. If that is not sufficient, the result is
``unavailable``: missing facts neither satisfy nor contradict an expectation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from agentguard.core.enums import RunStatus
from agentguard.observability import SpanKind, SpanStatus, ToolCallRecord, ToolCallSource, diagnose
from agentguard.observability.pricing import Amount, Currency, format_amount
from agentguard.testing.assertion import Assertion, CustomAssertion, Json, JsonObject
from agentguard.testing.execution import Execution
from agentguard.testing.results import CheckResult, excerpt


def _as_tuple(value: Any) -> Any:
    return (value,) if isinstance(value, str) else value


Name = Annotated[str, Field(pattern=r"\S")]
Texts = Annotated[
    tuple[Annotated[str, Field(min_length=1)], ...],
    BeforeValidator(_as_tuple),
    Field(min_length=1),
]
_FINISHED = [status for status in RunStatus if status not in (RunStatus.PENDING, RunStatus.RUNNING)]


class _OutputAssertion(Assertion):
    ignore_case: bool = False

    def check(self, execution: Execution) -> CheckResult:
        if execution.output is None:
            return self.unavailable(f"no output was recorded; the run is {execution.run.status}")
        text = execution.output.text
        if text is None:
            return self.unavailable(
                "the output has no text", actual=excerpt(execution.output.value)
            )
        return self._check_text(text)

    def _check_text(self, text: str) -> CheckResult:
        raise NotImplementedError

    def _contains(self, text: str, part: str) -> bool:
        return part.casefold() in text.casefold() if self.ignore_case else part in text


class OutputEquals(_OutputAssertion):
    """The output equals a text, or another JSON value.

    A text is compared with the text of the output, any other value with the
    output itself. ``ignore_whitespace`` treats every run of white space as one
    space and removes it at the ends.
    """

    type: Literal["output_equals"] = "output_equals"
    expected: Json
    ignore_whitespace: bool = False

    def check(self, execution: Execution) -> CheckResult:
        if isinstance(self.expected, str) or execution.output is None:
            return super().check(execution)
        actual = execution.output.value
        fields = {"expected": excerpt(self.expected), "actual": excerpt(actual)}
        if json_equal(actual, self.expected):
            return self.passed("the output equals the expected value", **fields)
        return self.failed("the output differs from the expected value", **fields)

    def _check_text(self, text: str) -> CheckResult:
        expected = str(self.expected)
        fields = {"expected": excerpt(expected), "actual": excerpt(text)}
        if self._normalized(text) == self._normalized(expected):
            return self.passed("the output equals the expected text", **fields)
        return self.failed("the output differs from the expected text", **fields)

    def _normalized(self, text: str) -> str:
        text = " ".join(text.split()) if self.ignore_whitespace else text
        return text.casefold() if self.ignore_case else text


class OutputContains(_OutputAssertion):
    """The output contains all of the texts, or any of them."""

    type: Literal["output_contains"] = "output_contains"
    texts: Texts
    match: Literal["all", "any"] = "all"

    def _check_text(self, text: str) -> CheckResult:
        missing = [part for part in self.texts if not self._contains(text, part)]
        fields = {
            "expected": list(self.texts),
            "actual": excerpt(text),
            "details": {"missing": missing},
        }
        found = len(self.texts) - len(missing)
        message = f"the output contains {found} of {len(self.texts)} expected texts"
        if not missing or (self.match == "any" and found):
            return self.passed(message, **fields)
        return self.failed(message, **fields)


class OutputExcludes(_OutputAssertion):
    """The output contains none of the texts."""

    type: Literal["output_excludes"] = "output_excludes"
    texts: Texts

    def _check_text(self, text: str) -> CheckResult:
        found = [part for part in self.texts if self._contains(text, part)]
        fields = {"actual": excerpt(text), "details": {"found": found}}
        if found:
            return self.failed(f"the output contains {len(found)} excluded texts", **fields)
        return self.passed("the output contains no excluded text", **fields)


class OutputMatches(_OutputAssertion):
    """A regular expression matches somewhere in the output.

    Use ``\\A`` and ``\\Z`` to match all of it. Patterns are not limited in
    time, so take them from trusted definitions only.
    """

    type: Literal["output_matches"] = "output_matches"
    pattern: str = Field(min_length=1)

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except (re.error, OverflowError, RecursionError) as error:
            raise ValueError(f"not a regular expression: {error}") from None
        return value

    def _check_text(self, text: str) -> CheckResult:
        fields = {"expected": self.pattern, "actual": excerpt(text)}
        if re.search(self.pattern, text, re.IGNORECASE if self.ignore_case else 0):
            return self.passed("the output matches the pattern", **fields)
        return self.failed("the output does not match the pattern", **fields)


class RunStatusIs(Assertion):
    """The run ended with a status."""

    type: Literal["run_status"] = "run_status"
    status: RunStatus

    @field_validator("status")
    @classmethod
    def _is_final(cls, value: RunStatus) -> RunStatus:
        if value not in _FINISHED:
            raise ValueError(f"must be a final status: {', '.join(_FINISHED)}")
        return value

    def check(self, execution: Execution) -> CheckResult:
        status = execution.run.status
        if status is self.status:
            return self.passed(f"the run is {status}")
        message = f"the run is {status}, not {self.status}"
        error = execution.trace.error
        if error and error.type:
            message += f" ({error.type})"
        if status not in _FINISHED:
            return self.unavailable(message)
        return self.failed(message)


class ToolCalled(Assertion):
    """A tool was called, by default at least once.

    ``times`` is an exact number, 0 for a tool that must not be called.
    ``arguments`` restricts the count to calls which have these arguments,
    among others. Failed calls count.
    """

    type: Literal["tool_called"] = "tool_called"
    name: Name
    times: NonNegativeInt | None = None
    min_times: NonNegativeInt | None = None
    max_times: NonNegativeInt | None = None
    arguments: JsonObject | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ToolCalled:
        if self.times is not None and (self.min_times, self.max_times) != (None, None):
            raise ValueError("times cannot be combined with min_times or max_times")
        low, high = self._bounds
        if high is not None and high < low:
            raise ValueError("max_times is less than min_times, which is 1 by default")
        return self

    @property
    def _bounds(self) -> tuple[int, int | None]:
        if self.times is not None:
            return self.times, self.times
        return 1 if self.min_times is None else self.min_times, self.max_times

    def check(self, execution: Execution) -> CheckResult:
        matches = [self._matches(call) for call in execution.content.tool_calls]
        known = sum(match is True for match in matches)
        possible: float = known + sum(match is None for match in matches)
        if not execution.content.tool_calls_complete:
            possible = math.inf
        low, high = self._bounds
        if high is None:
            expected = f"at least {low}"
        else:
            expected = str(low) if low == high else f"{low} to {high}"
        calls = "calls with these arguments" if self.arguments else "calls"
        message = f"{known} {calls} of {self.name} recorded, expected {expected}"
        fields = {
            "expected": self.arguments,
            "actual": excerpt(_describe(execution.content.tool_calls)),
        }
        return _decide(self, message, known, possible, low, high, **fields)

    def _matches(self, call: ToolCallRecord) -> bool | None:
        """Return ``None`` if it was not recorded whether the call matches."""
        if call.name is not None and call.name != self.name:
            return False
        if self.arguments:
            if call.arguments is None:
                return None
            given = call.arguments.value
            if not isinstance(given, dict) or not all(
                key in given and json_equal(given[key], value)
                for key, value in self.arguments.items()
            ):
                return False
        return None if call.name is None else True


class OnlyTools(Assertion):
    """No other tools than these were called. Without names, no tool was called."""

    type: Literal["only_tools"] = "only_tools"
    names: Annotated[tuple[Name, ...], BeforeValidator(_as_tuple)] = ()

    def check(self, execution: Execution) -> CheckResult:
        called = [call.name for call in execution.content.tool_calls]
        others = sorted({name for name in called if name is not None and name not in self.names})
        if others:
            return self.failed(f"unexpected tools were called: {', '.join(others)}")
        if None in called:
            return self.unavailable("a tool without a recorded name was called")
        if not execution.content.tool_calls_complete:
            return self.unavailable(_INCOMPLETE_TOOLS)
        return self.passed("no unexpected tool was called")


class ToolSequence(Assertion):
    """Tools were called in this order, with others in between unless ``exact``.

    The order is that in which the calls started or, if they are only known from
    messages, were requested.
    """

    type: Literal["tool_sequence"] = "tool_sequence"
    names: Annotated[tuple[Name, ...], Field(min_length=1)]
    exact: bool = False

    def check(self, execution: Execution) -> CheckResult:
        called = [call.name for call in execution.content.tool_calls]
        complete = execution.content.tool_calls_complete and None not in called
        shown = ", ".join(name or "unknown" for name in called) or "none"
        if self.exact:
            known = [name for name in called if name is not None]
            if complete and known == list(self.names):
                return self.passed("the tools were called in exactly the expected order")
            if complete or not _is_subsequence(known, self.names):
                return self.failed(f"the tools were not called in exactly this order: {shown}")
        elif _is_subsequence(self.names, called):
            return self.passed("the tools were called in the expected order")
        elif complete:
            return self.failed(f"the tools were not called in the expected order: {shown}")
        return self.unavailable(_INCOMPLETE_TOOLS)


class AgentExecuted(Assertion):
    """An agent of this name was active in the run.

    If the framework reports no agents, this is the ``agent_name`` of the run.
    """

    type: Literal["agent_executed"] = "agent_executed"
    name: Name

    def check(self, execution: Execution) -> CheckResult:
        spans = execution.trace.spans
        agents = {span.name for span in spans if span.kind is SpanKind.AGENT}
        names = {*agents, *(span.agent for span in spans)} - {None} or {execution.run.agent_name}
        if self.name in names:
            return self.passed(f"agent {self.name} was executed")
        if agents and None not in agents and execution.is_whole:
            return self.failed(
                f"agent {self.name} was not executed, only {', '.join(sorted(map(str, names)))}"
            )
        return self.unavailable("the trace does not tell which agents were active")


class StepExecuted(Assertion):
    """A step of this name was recorded, such as a chain or a graph node."""

    type: Literal["step_executed"] = "step_executed"
    name: Name

    def check(self, execution: Execution) -> CheckResult:
        names = [span.name for span in execution.trace.spans if span.kind is SpanKind.STEP]
        if self.name in names:
            return self.passed(f"step {self.name} was executed")
        if not names or not execution.content.steps_complete:
            return self.unavailable(f"step {self.name} was not recorded, but others may be missing")
        return self.failed(f"step {self.name} was not executed")


class ExpectedSpan(BaseModel):
    """A part of an expected sequence. Without a name, any span of the kind."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SpanKind
    name: Name | None = None

    def __str__(self) -> str:
        return f"{self.kind} {self.name}" if self.name else self.kind.value


class SpanSequence(Assertion):
    """Operations started in this order, with others in between.

    A step that was only observed when it finished has its place at its end.
    """

    type: Literal["span_sequence"] = "span_sequence"
    spans: Annotated[tuple[ExpectedSpan, ...], Field(min_length=1)]

    def check(self, execution: Execution) -> CheckResult:
        remaining = list(self.spans)
        for span in execution.trace.spans:
            if (
                remaining
                and span.kind is remaining[0].kind
                and remaining[0].name in (None, span.name)
            ):
                remaining.pop(0)
        found = len(self.spans) - len(remaining)
        message = f"{found} of {len(self.spans)} expected operations recorded in order"
        if not remaining:
            return self.passed(message)
        message += f"; missing next: {remaining[0]}"
        # Model and tool calls inside of a step can be unrecorded, like its other parts.
        if not execution.content.tool_calls_complete:
            return self.unavailable(message)
        return self.failed(message)


class MaxDuration(Assertion):
    """The run took at most this many seconds."""

    type: Literal["max_duration"] = "max_duration"
    seconds: float = Field(gt=0, allow_inf_nan=False)

    def check(self, execution: Execution) -> CheckResult:
        duration = execution.trace.run_duration
        if duration is None:
            return self.unavailable("the duration is unknown")
        message = f"the run took {duration.seconds:.3f} s ({duration.source})"
        message += f", limit {self.seconds:g} s"
        return _decide(self, message, duration.seconds, duration.seconds, 0, self.seconds)


class MaxTokens(Assertion):
    """The model calls used at most this many tokens."""

    type: Literal["max_tokens"] = "max_tokens"
    limit: NonNegativeInt
    count: Literal["total", "input", "output"] = "total"

    def check(self, execution: Execution) -> CheckResult:
        tokens = execution.metrics.tokens
        used = getattr(tokens, f"{self.count}_tokens")
        if used is None:
            return self.unavailable("token usage is unknown")
        complete = tokens.complete and execution.is_whole
        message = f"{'' if complete else 'at least '}{used} {self.count} tokens"
        message += f", limit {self.limit}"
        return _decide(self, message, used, used if complete else math.inf, 0, self.limit)


class MaxCost(Assertion):
    """The estimated cost was at most this amount. It needs a pricing table."""

    type: Literal["max_cost"] = "max_cost"
    amount: Amount
    currency: Currency

    def check(self, execution: Execution) -> CheckResult:
        estimate = execution.metrics.cost.estimated
        if estimate.amount is None:
            return self.unavailable("the cost is unknown")
        if estimate.currency != self.currency:
            return self.unavailable(
                f"the cost is known in {estimate.currency}, not in {self.currency}"
            )
        complete = estimate.complete and execution.is_whole
        message = (
            f"{'' if complete else 'at least '}{format_amount(estimate.amount)} {self.currency}"
            f", limit {format_amount(self.amount)}"
        )
        upper = estimate.amount if complete else Decimal("Infinity")
        return _decide(self, message, estimate.amount, upper, 0, self.amount)


class HasMetadata(Assertion):
    """The metadata of the run has a key, and this value if one is given."""

    type: Literal["has_metadata"] = "has_metadata"
    key: Name
    value: Json = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # An expected null is not the same as no expected value.
        data = handler(self)
        if "value" not in self.model_fields_set:
            data.pop("value", None)
        return data

    def check(self, execution: Execution) -> CheckResult:
        metadata = execution.run.metadata
        if self.key not in metadata:
            return self.failed(f"the run has no metadata {self.key}")
        if "value" not in self.model_fields_set:
            return self.passed(f"the run has metadata {self.key}")
        actual = metadata[self.key]
        fields = {"expected": excerpt(self.value), "actual": excerpt(actual)}
        if json_equal(actual, self.value):
            return self.passed(f"metadata {self.key} has the expected value", **fields)
        return self.failed(f"metadata {self.key} has another value", **fields)


class NoFailures(Assertion):
    """No operation failed. ``allow_recovered`` permits failures the run recovered from."""

    type: Literal["no_failures"] = "no_failures"
    allow_recovered: bool = False

    def check(self, execution: Execution) -> CheckResult:
        report = diagnose(execution.trace)
        failures = [
            failure
            for failure in report.failures
            if not (self.allow_recovered and failure.recovered)
        ]
        if failures:
            paths = [" > ".join(failure.path) for failure in failures[:5]]
            return self.failed(f"{len(failures)} operations failed: {'; '.join(paths)}")
        if execution.run.status is RunStatus.FAILED:
            return self.failed("the run failed")
        # The run completed, so it recovered from these.
        found = [
            call.name or "unknown"
            for call in execution.content.tool_calls
            if call.source is ToolCallSource.MESSAGE and call.status is SpanStatus.FAILED
        ]
        if found and not self.allow_recovered:
            return self.failed(f"{len(found)} tool calls failed: {', '.join(found[:5])}")
        if not execution.content.tool_calls_complete or report.incomplete:
            return self.unavailable("not every operation of the run was recorded")
        return self.passed("no operation failed")


_INCOMPLETE_TOOLS = "not every tool call of the run was recorded"

BUILT_IN: dict[str, type[Assertion]] = {
    model.model_fields["type"].default: model
    for model in (
        OutputEquals,
        OutputContains,
        OutputExcludes,
        OutputMatches,
        RunStatusIs,
        ToolCalled,
        OnlyTools,
        ToolSequence,
        AgentExecuted,
        StepExecuted,
        SpanSequence,
        MaxDuration,
        MaxTokens,
        MaxCost,
        HasMetadata,
        NoFailures,
        CustomAssertion,
    )
}
"""Assertions by the ``type`` with which a file names them."""


def json_equal(first: Any, second: Any) -> bool:
    """Compare JSON values. Unlike in Python, ``true`` is not 1."""
    if isinstance(first, bool) or isinstance(second, bool):
        return first is second
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            json_equal(value, second[key]) for key, value in first.items()
        )
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(map(json_equal, first, second))
    return bool(first == second)


def _decide(
    assertion: Assertion,
    message: str,
    lower: Any,
    upper: Any,
    minimum: Any,
    maximum: Any | None,
    **fields: Any,
) -> CheckResult:
    """Compare a value known to be from ``lower`` to ``upper`` with its limits."""
    if upper < minimum or (maximum is not None and lower > maximum):
        return assertion.failed(message, **fields)
    if lower >= minimum and (maximum is None or upper <= maximum):
        return assertion.passed(message, **fields)
    return assertion.unavailable(f"{message}; the record is incomplete", **fields)


def _is_subsequence(part: Sequence[str | None], whole: Sequence[str | None]) -> bool:
    remaining = iter(whole)
    return all(item in remaining for item in part)


def _describe(calls: Sequence[ToolCallRecord]) -> list[dict[str, Any]]:
    return [
        {"name": call.name, "arguments": call.arguments.value if call.arguments else None}
        for call in calls
    ]


__all__ = [
    "BUILT_IN",
    "AgentExecuted",
    "ExpectedSpan",
    "HasMetadata",
    "MaxCost",
    "MaxDuration",
    "MaxTokens",
    "NoFailures",
    "OnlyTools",
    "OutputContains",
    "OutputEquals",
    "OutputExcludes",
    "OutputMatches",
    "RunStatusIs",
    "SpanSequence",
    "StepExecuted",
    "ToolCalled",
    "ToolSequence",
    "json_equal",
]
