"""Results of checks and test cases."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from copy import deepcopy
from enum import StrEnum
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import to_jsonable_python

from agentguard.core.enums import RunStatus
from agentguard.testing.execution import Figures

_MAX_EXCERPT = 500


class CheckStatus(StrEnum):
    """Result of one check. ``UNAVAILABLE`` means that the recorded facts do not decide it."""

    PASSED = "passed"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class CaseStatus(StrEnum):
    """Result of a test case. Only ``PASSED`` is a success."""

    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    INCONCLUSIVE = "inconclusive"


class CheckResult(BaseModel):
    """Result of one check.

    ``message`` contains no inputs, outputs, or tool data. These are only in
    ``expected``, ``actual``, and ``details``, which ``without_content`` removes.
    """

    model_config = ConfigDict(frozen=True)

    check: str
    status: CheckStatus
    message: str
    expected: Any = None
    actual: Any = None
    details: dict[str, Any] = Field(default_factory=dict)

    def without_content(self) -> Self:
        return self.model_copy(update={"expected": None, "actual": None, "details": {}})


class CaseResult(BaseModel):
    """Result of one test case.

    ``error`` tells why there is no reliable result: no run was recorded, the
    output given by the target is unusable, or the target raised an exception
    although the run is completed.
    ``target_error`` is the type of the exception that the agent raised, which
    is not an error of the test: the case may expect a failed run.
    ``target_error_text`` is its message, which can contain content.
    """

    model_config = ConfigDict(frozen=True)

    case_id: str
    case_fingerprint: str
    name: str | None = None
    tags: tuple[str, ...] = ()
    status: CaseStatus
    run_id: UUID | None = None
    run_status: RunStatus | None = None
    checks: tuple[CheckResult, ...] = ()
    figures: Figures = Field(default_factory=Figures)
    error: str | None = None
    target_error: str | None = None
    target_error_text: str | None = None

    def without_content(self) -> Self:
        """Return the result without inputs, outputs, and tool data."""
        checks = tuple(check.without_content() for check in self.checks)
        return self.model_copy(update={"checks": checks, "target_error_text": None})


class SuiteSummary(BaseModel):
    """Numbers of cases by status. ``pass_rate`` is ``None`` without any case."""

    model_config = ConfigDict(frozen=True)

    total: int = 0
    passed: int = 0
    failed: int = 0
    error: int = 0
    inconclusive: int = 0

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.total if self.total else None

    @property
    def successful(self) -> bool:
        """Tell whether there was at least one case and all of them passed."""
        return self.total > 0 and self.passed == self.total

    @classmethod
    def of(cls, statuses: Iterable[CaseStatus]) -> Self:
        counts = Counter(status.value for status in statuses)
        return cls(total=counts.total(), **counts)


class SuiteResult(BaseModel):
    """Results of a suite in the order of its cases."""

    model_config = ConfigDict(frozen=True)

    suite: str
    cases: tuple[CaseResult, ...] = ()

    @property
    def summary(self) -> SuiteSummary:
        return SuiteSummary.of(case.status for case in self.cases)

    @property
    def passed(self) -> bool:
        return self.summary.successful


def combine(checks: Iterable[CheckResult]) -> CaseStatus:
    """Return the status of a case from its checks. A failed check is always conclusive."""
    statuses = {check.status for check in checks}
    if CheckStatus.FAILED in statuses:
        return CaseStatus.FAILED
    if CheckStatus.ERROR in statuses:
        return CaseStatus.ERROR
    if CheckStatus.UNAVAILABLE in statuses or not statuses:
        return CaseStatus.INCONCLUSIVE
    return CaseStatus.PASSED


def plain(value: Any) -> Any:
    """Return the value as JSON data for a report, with descriptions of what JSON cannot have."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    data = to_jsonable_python(value, fallback=repr)
    return plain(data) if type(data) is not type(value) else repr(value)


def excerpt(value: Any) -> Any:
    """Copy a value for a report, shortened if it is long."""
    text = value if isinstance(value, str) else repr(value)
    if len(text) <= _MAX_EXCERPT:
        return deepcopy(value)
    return f"{text[:_MAX_EXCERPT]}... ({len(text)} characters)"


__all__ = [
    "CaseResult",
    "CaseStatus",
    "CheckResult",
    "CheckStatus",
    "SuiteResult",
    "SuiteSummary",
    "combine",
    "excerpt",
    "plain",
]
