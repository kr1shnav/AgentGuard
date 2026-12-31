"""The interface of assertions, and assertions made of user functions."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from agentguard.testing.execution import Execution
from agentguard.testing.results import CheckResult, CheckStatus

AssertionFunction = Callable[..., "bool | CheckResult | None"]


class Assertion(BaseModel, ABC):
    """An expectation about one execution.

    A subclass defines ``type``, its parameters as fields, and ``check``, which
    must depend on the execution and these fields only. It returns a result with
    ``passed``, ``failed``, or ``unavailable``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str

    @property
    def label(self) -> str:
        """Return the name of the check in results."""
        return self.type

    @abstractmethod
    def check(self, execution: Execution) -> CheckResult:
        """Compare the execution with the expectation."""

    def passed(self, message: str, **fields: Any) -> CheckResult:
        return self._result(CheckStatus.PASSED, message, fields)

    def failed(self, message: str, **fields: Any) -> CheckResult:
        return self._result(CheckStatus.FAILED, message, fields)

    def unavailable(self, message: str, **fields: Any) -> CheckResult:
        return self._result(CheckStatus.UNAVAILABLE, message, fields)

    def _result(self, status: CheckStatus, message: str, fields: dict[str, Any]) -> CheckResult:
        return CheckResult(check=self.label, status=status, message=message, **fields)


class CustomAssertion(Assertion):
    """An assertion which calls ``function(execution, **params)``.

    The function returns ``True``, ``False``, or a ``CheckResult``, or raises
    ``AssertionError`` to fail and returns nothing to pass. In a file it is
    given by its name. ``version`` should change with the behaviour of the
    function, so that results of different versions are not compared.
    """

    type: Literal["custom"] = "custom"
    name: str = Field(pattern=r"\S")
    params: dict[str, JsonValue] = Field(default_factory=dict)
    version: str = "1"
    function: AssertionFunction = Field(exclude=True, repr=False)

    @property
    def label(self) -> str:
        return self.name

    def check(self, execution: Execution) -> CheckResult:
        try:
            result = self.function(execution, **self.params)
        except AssertionError as error:
            # Its text may quote content, so it is not the message.
            details = {"reason": str(error)} if str(error) else {}
            return self.failed("the assertion function failed", details=details)
        if inspect.iscoroutine(result):
            result.close()
            raise TypeError("assertion functions cannot be asynchronous")
        if isinstance(result, CheckResult):
            return result.model_copy(update={"check": self.label})
        if result is None or result is True:
            return self.passed("the assertion function passed")
        if result is False:
            return self.failed("the assertion function returned False")
        raise TypeError(f"an assertion function returned {type(result).__name__}, not bool")


def custom(
    function: AssertionFunction, *, name: str | None = None, version: str = "1", **params: Any
) -> CustomAssertion:
    """Make an assertion of a function, named like the function by default."""
    name = name or getattr(function, "__name__", type(function).__name__)
    return CustomAssertion(name=name, version=version, params=params, function=function)


def run_check(assertion: Assertion, execution: Execution) -> CheckResult:
    """Check an assertion. An exception becomes a result with the status ``error``."""
    try:
        return assertion.check(execution)
    except Exception as error:
        return CheckResult(
            check=assertion.label,
            status=CheckStatus.ERROR,
            message=f"the check raised {type(error).__name__}",
            details={"reason": str(error)},
        )


__all__ = [
    "Assertion",
    "AssertionFunction",
    "CustomAssertion",
    "custom",
    "run_check",
]
