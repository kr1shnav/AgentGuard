"""Command that summarises many runs."""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum
from typing import Annotated, Any

import typer

from agentguard.cli import _filters
from agentguard.cli._common import (
    JsonOption,
    database_url,
    echo_json,
    echo_lines,
    fail,
    open_storage,
    printable,
)
from agentguard.cli._render import format_seconds
from agentguard.storage import RunGroup, RunStatistics, StatisticsStorage, StorageError


class Grouping(StrEnum):
    """What run-stats can divide the runs by."""

    FRAMEWORK = "framework"
    DAY = "day"


def run_stats(
    ctx: typer.Context,
    status: _filters.Status = None,
    framework: _filters.Framework = None,
    agent: _filters.Agent = None,
    agent_contains: _filters.AgentContains = None,
    since: _filters.Since = None,
    until: _filters.Until = None,
    min_duration: _filters.MinDuration = None,
    max_duration: _filters.MaxDuration = None,
    failures: _filters.Failures = None,
    tool: _filters.Tool = None,
    model: _filters.Model = None,
    metadata: _filters.Metadata = None,
    by: Annotated[
        Grouping | None, typer.Option(help="Also list each framework, or each day in UTC.")
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Count runs, and show their success rate and durations.

    The success rate leaves out cancelled and unfinished runs. Durations are the
    time between the stored start and end of a run.
    """
    given = _filters.given_filters(
        status,
        framework,
        agent,
        agent_contains,
        since,
        until,
        min_duration,
        max_duration,
        failures,
        tool,
        model,
        metadata,
    )
    query = _filters.build_query(given)
    with open_storage(database_url(ctx), reading=True) as storage:
        if not isinstance(storage, StatisticsStorage):
            fail("the storage does not support statistics")
        try:
            statistics = storage.run_statistics(query)
        except StorageError as exc:
            fail(str(exc))
    if as_json:
        echo_json(_document(statistics))
    else:
        echo_lines(_render(statistics, by))


def _document(statistics: RunStatistics) -> dict[str, Any]:
    # Lists, because a key of an object cannot be null.
    return {
        **_group(statistics),
        "frameworks": [
            {"framework": name, **_group(group)} for name, group in statistics.by_framework.items()
        ],
        "days": [
            {"day": day and day.isoformat(), **_group(group)}
            for day, group in statistics.by_day.items()
        ],
    }


def _group(group: RunGroup) -> dict[str, Any]:
    fields = group.model_dump(mode="json", include={"total", "by_status", "duration"})
    return {**fields, "success_rate": group.success_rate}


def _render(statistics: RunStatistics, by: Grouping | None) -> Iterator[str]:
    yield f"Runs: {statistics.total}"
    if not statistics.total:
        return
    counts = sorted(statistics.by_status.items(), key=lambda item: -item[1])
    yield f"Status: {', '.join(f'{count} {status}' for status, count in counts)}"
    yield f"Success rate: {_rate(statistics)}"
    duration = statistics.duration
    if duration.mean_seconds is None:
        yield "Duration: unknown"
    else:
        shortest, longest = duration.min_seconds or 0, duration.max_seconds or 0
        yield (
            f"Duration: mean {format_seconds(duration.mean_seconds)}, "
            f"shortest {format_seconds(shortest)}, longest {format_seconds(longest)}"
            + (
                f" (known for {duration.known} of {statistics.total} runs)"
                if duration.known < statistics.total
                else ""
            )
        )
    if by is None:
        return
    yield ""
    groups: dict[Any, RunGroup]
    if by is Grouping.DAY:
        yield "Days (UTC):"
        groups = dict(statistics.by_day)
    else:
        yield "Frameworks:"
        most_first = sorted(statistics.by_framework.items(), key=lambda item: -item[1].total)
        groups = dict(most_first)
    for name, group in groups.items():
        label = "unknown" if name is None else printable(str(name))
        mean = group.duration.mean_seconds
        yield (
            f"  {label}: {group.total} {'run' if group.total == 1 else 'runs'}, "
            f"success rate {_rate(group)}, "
            f"mean duration {'unknown' if mean is None else format_seconds(mean)}"
        )


def _rate(group: RunGroup) -> str:
    return "unknown" if group.success_rate is None else f"{group.success_rate:.1%}"


__all__ = ["run_stats"]
