"""Backend-independent run queries and their results."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, TypeAlias

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    computed_field,
    model_validator,
)

from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun

MAX_PAGE_SIZE = 1000

_INT64 = 2**63
_Text = Annotated[str, Field(min_length=1)]
_Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


def _require_float(value: object) -> object:
    # Integers beyond the range of SQLite would otherwise lose precision here.
    if not isinstance(value, float):
        raise ValueError("value is not a float")
    return value


MetadataValue: TypeAlias = (
    StrictStr
    | StrictBool
    | Annotated[StrictInt, Field(ge=-_INT64, lt=_INT64)]
    | Annotated[StrictFloat, Field(allow_inf_nan=False), BeforeValidator(_require_float)]
    | None
)


class RunSort(StrEnum):
    """Orders in which runs can be returned."""

    STARTED_AT = "started_at"
    DURATION = "duration"
    AGENT_NAME = "agent_name"
    STATUS = "status"


class RunQuery(BaseModel):
    """Filters, order, and page of a run query.

    A run must match every filter that is set. Within ``statuses`` and
    ``frameworks`` one match is enough; an empty tuple does not filter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    statuses: Annotated[tuple[RunStatus, ...], Field(max_length=100)] = ()
    frameworks: Annotated[tuple[_Text, ...], Field(max_length=100)] = ()
    """Values of ``framework`` in the run metadata."""
    agent_name: _Text | None = None
    agent_name_contains: _Text | None = None
    """Literal part of the agent name; the case of ASCII letters is ignored."""
    started_from: AwareDatetime | None = None
    """Earliest start, inclusive."""
    started_before: AwareDatetime | None = None
    """Latest start, exclusive."""
    min_duration: _Seconds | None = None
    max_duration: _Seconds | None = None
    """Inclusive bounds in seconds of ``finished_at - started_at``.

    Either bound excludes runs without both times.
    """
    has_failures: bool | None = None
    """Whether the run failed or timed out, or any of its operations failed.

    An operation that ended with a control-flow exception did not fail.
    """
    tool_name: _Text | None = None
    model_name: _Text | None = None
    metadata: Annotated[dict[str, MetadataValue], Field(max_length=50)] = Field(
        default_factory=dict
    )
    """Required values of top-level metadata keys.

    Booleans and numbers are distinct, while ``1`` equals ``1.0``. ``None``
    matches a stored null, not a missing key.
    """
    sort_by: RunSort = RunSort.STARTED_AT
    """Runs without the start or duration sorted by come last in both directions."""
    descending: bool = True
    limit: Annotated[int, Field(ge=1, le=MAX_PAGE_SIZE)] = 50
    offset: Annotated[int, Field(ge=0, lt=_INT64)] = 0

    @model_validator(mode="after")
    def _validate_ranges(self) -> RunQuery:
        _require_order("started_from", self.started_from, "started_before", self.started_before)
        _require_order("min_duration", self.min_duration, "max_duration", self.max_duration)
        return self


def _require_order(
    low_name: str,
    low: datetime | float | None,
    high_name: str,
    high: datetime | float | None,
) -> None:
    if low is not None and high is not None and low > high:  # type: ignore[operator]
        raise ValueError(f"{low_name} cannot exceed {high_name}")


class DurationSummary(BaseModel):
    """Time between the stored start and end of the ``known`` runs, ``None`` without any."""

    model_config = ConfigDict(frozen=True)

    known: int = 0
    mean_seconds: float | None = None
    min_seconds: float | None = None
    max_seconds: float | None = None


class RunGroup(BaseModel):
    """Numbers of runs by status, and their durations. Statuses without runs are absent."""

    model_config = ConfigDict(frozen=True)

    total: int = 0
    by_status: dict[RunStatus, int] = Field(default_factory=dict)
    duration: DurationSummary = Field(default_factory=DurationSummary)

    @property
    def success_rate(self) -> float | None:
        """Return the completed share of the runs that completed, failed, or timed out.

        Cancelled and unfinished runs tell nothing about success.
        """
        completed = self.by_status.get(RunStatus.COMPLETED, 0)
        failed = self.by_status.get(RunStatus.FAILED, 0) + self.by_status.get(
            RunStatus.TIMED_OUT, 0
        )
        return completed / (completed + failed) if completed + failed else None


class RunStatistics(RunGroup):
    """Figures of all matching runs.

    ``by_framework`` has the key ``None`` for runs without a recorded framework,
    and ``by_day`` for runs without a start. Days are in UTC and in order.
    """

    by_framework: dict[str | None, RunGroup] = Field(default_factory=dict)
    by_day: dict[date | None, RunGroup] = Field(default_factory=dict)


class EventPosition(BaseModel):
    """How many events of a run are stored, and the highest sequence among them.

    Events can be stored out of order, so either can change without the other.
    """

    model_config = ConfigDict(frozen=True)

    count: int
    last_sequence: int | None


class RunPage(BaseModel):
    """One page of matching runs and the number of all matches."""

    model_config = ConfigDict(frozen=True)

    runs: tuple[AgentRun, ...]
    total: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1)]
    offset: Annotated[int, Field(ge=0)]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_more(self) -> bool:
        """Whether runs follow this page."""
        return self.offset + len(self.runs) < self.total
