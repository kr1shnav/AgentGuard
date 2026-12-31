"""Built-in assertions, including what they do if facts are missing."""

import pytest
from evaluation_support import PRICING, execution, llm, record, tool
from pydantic import ValidationError

from agentguard.core.enums import RunStatus
from agentguard.testing import build_execution, run_check
from agentguard.testing.assertions import (
    BUILT_IN,
    AgentExecuted,
    HasMetadata,
    MaxCost,
    MaxDuration,
    MaxTokens,
    NoFailures,
    OnlyTools,
    OutputContains,
    OutputEquals,
    OutputExcludes,
    OutputMatches,
    RunStatusIs,
    SpanSequence,
    StepExecuted,
    ToolCalled,
    ToolSequence,
    json_equal,
)

PASSED, FAILED, UNKNOWN = "passed", "failed", "unavailable"


def status(assertion, *calls, **options):
    run = execution(*calls, **options)
    result = run_check(assertion, run)
    assert result == run_check(assertion, run)  # Checks are deterministic.
    assert result.check == assertion.type
    assert result.message
    return result.status


@pytest.mark.parametrize(
    ("assertion", "output", "expected"),
    [
        (OutputEquals(expected="Paris"), "Paris", PASSED),
        (OutputEquals(expected="Paris"), "paris", FAILED),
        (OutputEquals(expected="Paris", ignore_case=True), "PARIS", PASSED),
        (OutputEquals(expected="a b"), " a\n b ", FAILED),
        (OutputEquals(expected="a b", ignore_whitespace=True), " a\n b ", PASSED),
        (OutputEquals(expected="Paris"), {"type": "ai", "content": "Paris"}, PASSED),
        (OutputEquals(expected=""), "", PASSED),
        (OutputEquals(expected="1"), 1, UNKNOWN),
        (OutputEquals(expected={"a": [1]}), {"a": [1.0]}, PASSED),
        (OutputEquals(expected={"a": True}), {"a": 1}, FAILED),
        (OutputEquals(expected=None), None, PASSED),
        (OutputEquals(expected=None), "", FAILED),
        (OutputContains(texts="is"), "This", PASSED),
        (OutputContains(texts=("this", "x")), "This", FAILED),
        (OutputContains(texts=("this", "x"), ignore_case=True), "This", FAILED),
        (OutputContains(texts=("this", "x"), ignore_case=True, match="any"), "This", PASSED),
        (OutputContains(texts="x", match="any"), "This", FAILED),
        (OutputContains(texts="x"), {"a": "x"}, UNKNOWN),
        (OutputExcludes(texts=("x", "y")), "abc", PASSED),
        (OutputExcludes(texts=("x", "B"), ignore_case=True), "abc", FAILED),
        (OutputMatches(pattern=r"\d+"), "order 12", PASSED),
        (OutputMatches(pattern=r"\A\d+\Z"), "order 12", FAILED),
        (OutputMatches(pattern="ORDER", ignore_case=True), "order 12", PASSED),
    ],
)
def test_output(assertion, output, expected) -> None:
    assert status(assertion, output=output) == expected


@pytest.mark.parametrize(
    "assertion",
    [
        OutputEquals(expected="x"),
        OutputEquals(expected=None),
        OutputContains(texts="x"),
        OutputExcludes(texts="x"),
        OutputMatches(pattern="x"),
    ],
)
@pytest.mark.parametrize("options", [{"output": ...}, {"status": RunStatus.FAILED}])
def test_unknown_output_decides_nothing(assertion, options) -> None:
    assert status(assertion, **options) == UNKNOWN


def test_diagnostics_of_the_output() -> None:
    result = run_check(OutputContains(texts=("a", "secret")), execution(output="a" * 600))
    assert result.message == "the output contains 1 of 2 expected texts"
    assert result.details == {"missing": ["secret"]}
    assert result.expected == ["a", "secret"]
    assert result.actual.endswith("(600 characters)")


def test_run_status() -> None:
    assert status(RunStatusIs(status="completed")) == PASSED
    assert status(RunStatusIs(status="failed"), status=RunStatus.FAILED) == PASSED
    assert status(RunStatusIs(status="completed"), status=RunStatus.RUNNING) == UNKNOWN
    result = run_check(
        RunStatusIs(status="completed"), execution(status=RunStatus.FAILED, error="KeyError")
    )
    assert result.status == FAILED
    assert result.message == "the run is failed, not completed (KeyError)"


@pytest.mark.parametrize(
    ("options", "count", "expected"),
    [
        ({}, 0, FAILED),
        ({}, 1, PASSED),
        ({"times": 1}, 1, PASSED),
        ({"times": 1}, 2, FAILED),
        ({"times": 0}, 0, PASSED),
        ({"times": 0}, 1, FAILED),
        ({"min_times": 2}, 1, FAILED),
        ({"min_times": 0, "max_times": 1}, 0, PASSED),
        ({"max_times": 1}, 0, FAILED),
        ({"max_times": 1}, 2, FAILED),
    ],
)
def test_number_of_tool_calls(options, count, expected) -> None:
    calls = [tool("add")] * count + [tool("other")]
    assert status(ToolCalled(name="add", **options), *calls) == expected


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, PASSED),
        ({"min_times": 2}, UNKNOWN),
        ({"times": 1}, UNKNOWN),
        ({"times": 0}, FAILED),
        ({"max_times": 5}, UNKNOWN),
    ],
)
def test_tool_calls_with_missing_events(options, expected) -> None:
    assert status(ToolCalled(name="add", **options), tool("add"), gap=True) == expected


def test_arguments_of_tool_calls() -> None:
    call = tool("add", arguments={"a": 1, "b": 2})
    assert status(ToolCalled(name="add", arguments={"a": 1}), call) == PASSED
    assert status(ToolCalled(name="add", arguments={"a": 2}), call) == FAILED
    assert status(ToolCalled(name="add", arguments={"c": None}), call) == FAILED
    assert status(ToolCalled(name="add", arguments={"a": 1}, times=1), call, tool("add")) == UNKNOWN
    assert status(ToolCalled(name="add", arguments={"a": 1}), tool("add")) == UNKNOWN
    assert status(ToolCalled(name="add", arguments={"a": 1}), tool("add", arguments="x")) == FAILED
    assert status(ToolCalled(name="add"), tool(None)) == UNKNOWN


def test_only_tools() -> None:
    assert status(OnlyTools(names=("add",)), tool("add"), tool("add")) == PASSED
    assert status(OnlyTools()) == PASSED
    assert status(OnlyTools(names="add"), tool("add"), gap=True) == UNKNOWN
    assert status(OnlyTools(names="add"), tool(None)) == UNKNOWN
    assert status(OnlyTools(names="add"), tool("rm"), gap=True) == FAILED
    result = run_check(OnlyTools(names="add"), execution(tool("rm"), tool("add"), tool("ls")))
    assert result.message == "unexpected tools were called: ls, rm"


@pytest.mark.parametrize(
    ("exact", "called", "gap", "expected"),
    [
        (False, "a x b", False, PASSED),
        (False, "a x b", True, PASSED),
        (False, "b a", False, FAILED),
        (False, "b a", True, UNKNOWN),
        (True, "a b", False, PASSED),
        (True, "a b", True, UNKNOWN),
        (True, "a", True, UNKNOWN),
        (True, "a", False, FAILED),
        (True, "a x b", True, FAILED),
        (True, "b a", False, FAILED),
    ],
)
def test_tool_sequence(exact, called, gap, expected) -> None:
    calls = [tool(name) for name in called.split()]
    assert status(ToolSequence(names=("a", "b"), exact=exact), *calls, gap=gap) == expected


def test_agent_executed() -> None:
    assert status(AgentExecuted(name="Helper"), agent="Helper") == PASSED
    assert status(AgentExecuted(name="bot"), agent="Helper") == FAILED
    assert status(AgentExecuted(name="bot")) == PASSED
    assert status(AgentExecuted(name="Other"), agent="Helper") == FAILED
    assert status(AgentExecuted(name="Other"), agent="Helper", gap=True) == UNKNOWN
    assert status(AgentExecuted(name="Other")) == UNKNOWN
    assert status(AgentExecuted(name="Inner"), tool(agent="Inner")) == PASSED


def test_step_executed() -> None:
    assert status(StepExecuted(name="main")) == PASSED
    assert status(StepExecuted(name="main"), observed=False) == PASSED
    assert status(StepExecuted(name="other")) == FAILED
    assert status(StepExecuted(name="other"), gap=True) == UNKNOWN
    assert status(StepExecuted(name="other"), observed=False) == UNKNOWN
    assert status(StepExecuted(name="other"), agent="A") == UNKNOWN


def test_span_sequence() -> None:
    def sequence(*spans):
        return SpanSequence(
            spans=[dict(zip(("kind", "name"), span.split(), strict=False)) for span in spans]
        )

    calls = [llm(), tool("add"), llm()]
    assert status(sequence("step main", "llm", "tool add", "llm"), *calls) == PASSED
    assert status(sequence("tool add", "tool add"), *calls) == FAILED
    assert status(sequence("tool add", "tool add"), *calls, gap=True) == UNKNOWN
    assert run_check(sequence("tool", "tool sub"), execution(*calls)).message == (
        "1 of 2 expected operations recorded in order; missing next: tool sub"
    )


def test_duration() -> None:
    assert status(MaxDuration(seconds=2)) == PASSED
    assert status(MaxDuration(seconds=1.9)) == FAILED
    assert status(MaxDuration(seconds=2), seconds=None) == UNKNOWN


@pytest.mark.parametrize(
    ("limit", "calls", "options", "expected"),
    [
        (15, [llm()], {}, PASSED),
        (14, [llm()], {}, FAILED),
        (15, [llm(), llm(None)], {}, UNKNOWN),
        (14, [llm(), llm(None)], {}, FAILED),
        (15, [llm()], {"gap": True}, UNKNOWN),
        (15, [llm(None)], {}, UNKNOWN),
        (0, [], {}, UNKNOWN),
    ],
)
def test_tokens(limit, calls, options, expected) -> None:
    assert status(MaxTokens(limit=limit), *calls, **options) == expected


def test_input_and_output_tokens() -> None:
    assert status(MaxTokens(limit=10, count="input"), llm()) == PASSED
    assert status(MaxTokens(limit=4, count="output"), llm()) == FAILED


@pytest.mark.parametrize(
    ("amount", "calls", "options", "expected"),
    [
        ("0.00002", [llm()], {}, PASSED),
        ("0.000019", [llm()], {}, FAILED),
        ("0.00002", [llm(), llm(model="unpriced")], {}, UNKNOWN),
        ("0.000019", [llm(), llm(model="unpriced")], {}, FAILED),
        ("1", [llm()], {"pricing": None}, UNKNOWN),
        ("1", [], {}, UNKNOWN),
    ],
)
def test_cost(amount, calls, options, expected) -> None:
    assert status(MaxCost(amount=amount, currency="USD"), *calls, **options) == expected


def test_cost_in_another_currency_is_not_converted() -> None:
    assert status(MaxCost(amount="1", currency="EUR"), llm()) == UNKNOWN


def test_metadata() -> None:
    options = {"metadata": {"version": 2, "none": None}}
    assert status(HasMetadata(key="version"), **options) == PASSED
    assert status(HasMetadata(key="other"), **options) == FAILED
    assert status(HasMetadata(key="version", value=2), **options) == PASSED
    assert status(HasMetadata(key="version", value="2"), **options) == FAILED
    assert status(HasMetadata(key="none", value=None), **options) == PASSED
    assert status(HasMetadata(key="version", value=None), **options) == FAILED


def test_no_failures() -> None:
    assert status(NoFailures(), tool()) == PASSED
    assert status(NoFailures(), observed=False) == UNKNOWN
    assert status(NoFailures(), status=RunStatus.FAILED) == FAILED
    recovered = tool("find", error="TimeoutError")
    assert status(NoFailures(allow_recovered=True), recovered) == PASSED
    message = {"type": "tool", "tool_call_id": "1", "name": "find", "status": "error"}
    options = {"observed": False, "output": {"messages": [message]}}
    assert status(NoFailures(), **options) == FAILED
    assert status(NoFailures(allow_recovered=True), **options) == UNKNOWN
    result = run_check(NoFailures(), execution(recovered))
    assert (result.status, result.message) == (FAILED, "1 operations failed: main > find")


@pytest.mark.parametrize(
    ("model", "arguments"),
    [
        (OutputContains, {"texts": ()}),
        (OutputContains, {"texts": ""}),
        (OutputMatches, {"pattern": "("}),
        (RunStatusIs, {"status": "running"}),
        (ToolCalled, {"name": " "}),
        (ToolCalled, {"name": "a", "times": -1}),
        (ToolCalled, {"name": "a", "times": 1, "max_times": 1}),
        (ToolCalled, {"name": "a", "max_times": 0}),
        (ToolSequence, {"names": ()}),
        (SpanSequence, {"spans": [{"kind": "unknown"}]}),
        (MaxDuration, {"seconds": 0}),
        (MaxDuration, {"seconds": float("nan")}),
        (MaxTokens, {"limit": -1}),
        (MaxCost, {"amount": 1, "currency": "usd"}),
        (MaxCost, {"amount": -1, "currency": "USD"}),
        (OutputEquals, {}),
        (OutputEquals, {"expected": float("nan")}),
        (ToolCalled, {"name": "a", "arguments": {"x": "\ud800"}}),
    ],
)
def test_invalid_parameters(model, arguments) -> None:
    with pytest.raises(ValidationError):
        model(**arguments)


def test_types_are_unique_and_survive_json() -> None:
    assert len(BUILT_IN) == 17
    for assertion in (HasMetadata(key="k"), HasMetadata(key="k", value=None), OnlyTools()):
        restored = type(assertion).model_validate_json(assertion.model_dump_json())
        assert restored.model_fields_set >= assertion.model_fields_set - {"type"}
        assert ("value" in restored.model_fields_set) == ("value" in assertion.model_fields_set)


def test_json_equal() -> None:
    assert json_equal([{"a": 1}], [{"a": 1.0}])
    assert not json_equal([0], [False])
    assert not json_equal({"a": 1}, {"a": 1, "b": 1})
    assert not json_equal([1], [1, 2])
    assert not json_equal("1", 1)


@pytest.mark.parametrize("kept", range(2, 10))
def test_lost_end_of_a_completed_run_proves_nothing(kept) -> None:
    """The remaining events have no gap, but the run did more than they show."""
    run, events = record(tool("add"), tool("delete_all"), llm())
    assert len(events) == 10
    lost = build_execution(run, events[:kept], PRICING)
    assert not lost.is_whole
    for assertion in (
        OnlyTools(names=("add", "delete_all")),
        ToolCalled(name="other", times=0),
        NoFailures(),
        MaxTokens(limit=1000),
        MaxCost(amount=1, currency="USD"),
    ):
        assert assertion.check(lost).status == "unavailable", assertion
    assert lost.figures().tool_calls is lost.figures().total_tokens is None


def test_tool_without_an_end_is_not_a_success() -> None:
    for status in (RunStatus.COMPLETED, RunStatus.CANCELLED):
        run, events = record(tool("add"), status=status)
        kept = [event for event in events if event.event_type != "tool_completed"]
        events = [event.model_copy(update={"sequence": n}) for n, event in enumerate(kept, 1)]
        found = build_execution(run, events)
        assert NoFailures().check(found).status == "unavailable"
        assert found.figures().failed_tool_calls is None


def test_pattern_which_cannot_be_compiled() -> None:
    with pytest.raises(ValidationError, match="not a regular expression"):
        OutputMatches(pattern="a{99999999999}")
