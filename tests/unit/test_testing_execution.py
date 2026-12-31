"""The view of a run on which checks work, and custom assertions."""

import asyncio
from decimal import Decimal
from typing import Literal
from uuid import uuid4

import pytest
from evaluation_support import PRICING, execution, llm, record, tool
from pydantic import ValidationError

from agentguard.core.enums import RunStatus
from agentguard.storage import (
    AsyncSQLiteStorageBackend,
    SQLiteStorageBackend,
    StorageNotFoundError,
)
from agentguard.testing import (
    Assertion,
    CaseResult,
    CaseStatus,
    CheckResult,
    CheckStatus,
    SuiteResult,
    SuiteSummary,
    aload_execution,
    build_execution,
    custom,
    load_execution,
    run_check,
)
from agentguard.testing.results import combine, excerpt


def test_figures_of_a_completely_recorded_run() -> None:
    figures = execution(llm(10, 5), tool("a"), tool("b", error="E"), llm(1, 1)).figures()
    assert figures.model_dump() == {
        "duration_seconds": 2.0,
        "input_tokens": 11,
        "output_tokens": 6,
        "total_tokens": 17,
        "estimated_cost": Decimal("0.000023"),
        "currency": "USD",
        "model_calls": 2,
        "tool_calls": ("a", "b"),
        "failed_tool_calls": 1,
    }


@pytest.mark.parametrize(
    "run",
    [
        execution(observed=False, seconds=None),
        execution(llm(), tool(), gap=True, seconds=None),
        execution(llm(), tool(), status=RunStatus.RUNNING),
    ],
    ids=["steps only", "missing events", "unfinished"],
)
def test_figures_which_do_not_cover_the_run_are_unknown(run) -> None:
    assert set(run.figures().model_dump().values()) == {None}


def test_partial_usage_and_missing_prices_give_no_totals() -> None:
    figures = execution(llm(), llm(None)).figures()
    assert (figures.total_tokens, figures.estimated_cost, figures.model_calls) == (None, None, 2)
    figures = execution(llm(), pricing=None).figures()
    assert (figures.total_tokens, figures.estimated_cost, figures.currency) == (15, None, None)
    figures = execution().figures()
    assert (figures.total_tokens, figures.estimated_cost, figures.model_calls) == (None, None, None)
    assert figures.tool_calls == ()


def test_replacing_the_output_leaves_the_execution_unchanged() -> None:
    original = execution(output=...)
    assert original.output is None
    assert original.with_output(None).output.value is None
    assert original.with_output("x").output.text == "x"
    assert original.with_output((1, 2)).output.value == [1, 2]
    for value in (object(), float("inf"), "\ud800"):
        with pytest.raises(ValueError):
            original.with_output(value)
    assert original.output is None


def test_sync_and_async_storage_give_the_same_execution(tmp_path) -> None:
    run, events = record(llm(), tool(arguments={"a": 1}, output=2))
    expected = build_execution(run, events, PRICING)
    path = tmp_path / "runs.sqlite"
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(run)
        storage.save_events(events)
        assert load_execution(storage, run.id, PRICING) == expected
        with pytest.raises(StorageNotFoundError):
            load_execution(storage, uuid4())

    class Plain:
        """An asynchronous storage without queries."""

        def __init__(self, storage):
            self.get_run, self.get_events = storage.get_run, storage.get_events

    async def read():
        async with AsyncSQLiteStorageBackend(path) as storage:
            assert await aload_execution(storage, run.id, PRICING) == expected
            assert await aload_execution(Plain(storage), run.id, PRICING) == expected
            with pytest.raises(StorageNotFoundError):
                await aload_execution(storage, uuid4())

    asyncio.run(read())


class IsShort(Assertion):
    type: Literal["is_short"] = "is_short"
    limit: int

    def check(self, execution):
        text = execution.output.text
        return (self.passed if len(text) <= self.limit else self.failed)(f"limit {self.limit}")


def test_assertion_class() -> None:
    assert run_check(IsShort(limit=4), execution()).status is CheckStatus.PASSED
    assert run_check(IsShort(limit=3), execution()) == CheckResult(
        check="is_short", status=CheckStatus.FAILED, message="limit 3"
    )
    with pytest.raises(ValidationError):
        IsShort(limit=1, other=2)


def raising(error):
    def function(execution):
        raise error

    return function


@pytest.mark.parametrize(
    ("function", "status"),
    [
        (lambda run: True, "passed"),
        (lambda run: None, "passed"),
        (lambda run: False, "failed"),
        (raising(AssertionError("because")), "failed"),
        (raising(AssertionError()), "failed"),
        (raising(KeyError("secret")), "error"),
        (lambda run: 1, "error"),
        (
            lambda run: CheckResult(check="x", status=CheckStatus.UNAVAILABLE, message="m"),
            "unavailable",
        ),
    ],
)
def test_assertion_function(function, status) -> None:
    result = run_check(custom(function, name="mine"), execution())
    assert (result.check, result.status) == ("mine", status)
    assert "secret" not in result.message
    assert "because" not in result.message


def test_assertion_function_with_parameters() -> None:
    def longer_than(run, length):
        return len(run.output.text) > length

    assertion = custom(longer_than, length=3, version="2")
    assert run_check(assertion, execution()).status is CheckStatus.PASSED
    assert assertion.model_dump() == {
        "type": "custom",
        "name": "longer_than",
        "params": {"length": 3},
        "version": "2",
    }


def test_assertion_function_cannot_change_the_execution() -> None:
    run = execution(output=["a"])
    run_check(custom(lambda run: run.output.value.append("b")), run)
    assert run.output.value == ["a"]


def test_message_of_a_custom_result_is_treated_as_content() -> None:
    result = CheckResult(check="", status="failed", message="secret", details={"a": 1})
    result = run_check(custom(lambda run: result, name="mine"), execution())
    assert result.message == "the assertion function returned failed"
    assert result.details == {"a": 1, "message": "secret"}


def test_asynchronous_assertion_function_is_an_error() -> None:
    async def check(run):
        return True

    assert run_check(custom(check), execution()).status is CheckStatus.ERROR


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        ("passed passed", "passed"),
        ("passed unavailable", "inconclusive"),
        ("unavailable error", "error"),
        ("error unavailable failed", "failed"),
        ("", "inconclusive"),
    ],
)
def test_status_of_a_case(statuses, expected) -> None:
    checks = [CheckResult(check="c", status=s, message="") for s in statuses.split()]
    assert combine(checks) == expected


def test_summary() -> None:
    empty = SuiteResult(suite="s")
    assert (empty.passed, empty.summary.pass_rate) == (False, None)
    cases = [
        CaseResult(case_id=str(i), case_fingerprint="", status=status)
        for i, status in enumerate(["passed", "passed", "failed", "inconclusive"])
    ]
    result = SuiteResult(suite="s", cases=cases)
    assert result.summary == SuiteSummary(total=4, passed=2, failed=1, inconclusive=1)
    assert (result.passed, result.summary.pass_rate) == (False, 0.5)
    assert SuiteResult(suite="s", cases=cases[:2]).passed


def test_content_can_be_removed() -> None:
    check = CheckResult(
        check="c",
        status=CheckStatus.FAILED,
        message="m",
        expected="secret",
        actual="secret",
        details={"a": "secret"},
    )
    case = CaseResult(
        case_id="1", case_fingerprint="", status=CaseStatus.FAILED, checks=(check,)
    ).without_content()
    assert "secret" not in case.model_dump_json()
    assert case.checks[0].message == "m"


def test_excerpt() -> None:
    assert excerpt("x" * 500) == "x" * 500
    assert excerpt("x" * 501) == "x" * 500 + "... (501 characters)"
    value = [[1]]
    copied = excerpt(value)
    value[0].append(2)
    assert copied == [[1]]
    assert excerpt(["x" * 600]).endswith("(604 characters)")
