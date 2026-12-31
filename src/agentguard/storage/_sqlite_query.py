"""Translation of run queries to SQLite expressions."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import (
    ColumnElement,
    Table,
    and_,
    case,
    exists,
    func,
    literal,
    literal_column,
    not_,
    or_,
    select,
)

from agentguard.core.enums import RunStatus
from agentguard.storage.query import RunQuery, RunSort

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_MAX_INTEGER = 2**63 - 1

# json.dumps writes NaN and Infinity, which json_valid rejects but newer
# versions of SQLite can read.
_IS_JSON = (
    "json_error_position({0}) = 0" if sqlite3.sqlite_version_info >= (3, 42) else "json_valid({0})"
)


def _microseconds(column: str) -> str:
    """Return SQL for the exact microseconds since 1970 of an ISO 8601 column.

    The text cannot be compared because offsets differ, and the date functions
    of SQLite round to milliseconds. They convert only the whole local seconds
    here; the fraction and the offset are applied as integers. The result is
    NULL if the text is not a timestamp. Taking the text apart also keeps
    "now" from being understood as the current time.
    """
    # datetime.isoformat writes no fraction or exactly six digits.
    offset = f"20 + 7 * (substr({column}, 20, 1) = '.')"

    def part(position: int) -> str:
        return f"CAST(substr({column}, {offset} + {position}, 2) AS INTEGER)"

    return (
        f"((CAST(strftime('%s', substr({column}, 1, 10) || ' ' || substr({column}, 12, 8))"
        f" AS INTEGER)"
        f" - CASE substr({column}, {offset}, 1) WHEN '-' THEN -1 ELSE 1 END"
        f" * ({part(1)} * 3600 + {part(4)} * 60 + {part(7)})) * 1000000"
        f" + CASE substr({column}, 20, 1) WHEN '.'"
        f" THEN CAST(substr({column}, 21, 6) AS INTEGER) ELSE 0 END)"
    )


STARTED = _microseconds("started_at")
DURATION = f"({_microseconds('finished_at')} - {STARTED})"

_SORT_COLUMNS = {
    RunSort.STARTED_AT: STARTED,
    RunSort.DURATION: DURATION,
    RunSort.AGENT_NAME: "agent_name",
    RunSort.STATUS: "status",
}

_US_PER_DAY = 86_400_000_000
# Integer division rounds towards zero, so the remainder is made positive first.
_TIME_OF_DAY = f"(({STARTED} % {_US_PER_DAY} + {_US_PER_DAY}) % {_US_PER_DAY})"
DAY = f"(({STARTED} - {_TIME_OF_DAY}) / {_US_PER_DAY})"
KNOWN_DURATION = f"CASE WHEN {DURATION} >= 0 THEN {DURATION} END"


def _event_types(*names: str) -> str:
    return f"event_type IN ({', '.join(repr(name) for name in names)})"


FAILED_EVENTS = _event_types("run_failed", "llm_failed", "tool_failed", "step_failed")
TOOL_EVENTS = _event_types("tool_started", "tool_completed", "tool_failed")
MODEL_EVENTS = _event_types("llm_started", "llm_completed", "llm_failed")

# Other filters gained little from an index; see scripts/benchmark_observability.py.
# SQLite uses these only for the same expressions as in the queries, so a change
# of an expression needs an index with a new name.
INDEXES = {
    "ix_runs_started_at_us": f"runs ({STARTED}, id)",
    "ix_events_failed_run_id": f"events (run_id) WHERE {FAILED_EVENTS}",
}


def _json(function: str, column: str, path: str) -> ColumnElement[Any]:
    """Apply a JSON function, giving NULL for text that is not JSON."""
    return literal_column(
        f"CASE WHEN {_IS_JSON.format(column)} THEN {function}({column}, '{path}') END"
    )


def run_conditions(query: RunQuery, runs: Table, events: Table) -> list[ColumnElement[bool]]:
    """Return the conditions a run must meet to match ``query``."""
    conditions: list[ColumnElement[bool]] = []
    if query.statuses:
        conditions.append(runs.c.status.in_([status.value for status in query.statuses]))
    if query.frameworks:
        conditions.append(_json("json_extract", "metadata", "$.framework").in_(query.frameworks))
    if query.agent_name is not None:
        conditions.append(runs.c.agent_name == query.agent_name)
    if query.agent_name_contains is not None:
        conditions.append(runs.c.agent_name.contains(query.agent_name_contains, autoescape=True))

    started, duration = literal_column(STARTED), literal_column(DURATION)
    if query.started_from is not None:
        conditions.append(started >= (query.started_from - _EPOCH) // _MICROSECOND)
    if query.started_before is not None:
        conditions.append(started < (query.started_before - _EPOCH) // _MICROSECOND)
    if query.min_duration is not None:
        conditions.append(duration >= _duration_bound(query.min_duration))
    if query.max_duration is not None:
        conditions.append(duration <= _duration_bound(query.max_duration))

    def has_event(types: str, condition: ColumnElement[bool]) -> ColumnElement[bool]:
        return exists(
            select(literal(1))
            .select_from(events)
            .where(events.c.run_id == runs.c.id, literal_column(types), condition)
            .correlate(runs)
        )

    if query.has_failures is not None:
        control_flow = _json("json_type", "payload", "$.control_flow")
        failed = or_(
            runs.c.status.in_([RunStatus.FAILED.value, RunStatus.TIMED_OUT.value]),
            has_event(FAILED_EVENTS, func.coalesce(control_flow, "") != "true"),
        )
        conditions.append(failed if query.has_failures else not_(failed))
    if query.tool_name is not None:
        name = _json("json_extract", "payload", "$.name")
        conditions.append(has_event(TOOL_EVENTS, name == query.tool_name))
    if query.model_name is not None:
        name = _json("json_extract", "payload", "$.model.name")
        conditions.append(has_event(MODEL_EVENTS, name == query.model_name))

    conditions.extend(_metadata_condition(key, value) for key, value in query.metadata.items())
    return conditions


def framework_name() -> ColumnElement[Any]:
    """Return the framework of a run, or NULL if the metadata has no such text."""
    is_text = _json("json_type", "metadata", "$.framework") == "text"
    return case((is_text, _json("json_extract", "metadata", "$.framework")))


def run_order(query: RunQuery) -> list[ColumnElement[Any]]:
    """Return a total order of runs; unknown values come last."""
    column: ColumnElement[Any] = literal_column(_SORT_COLUMNS[query.sort_by])
    run_id: ColumnElement[Any] = literal_column("runs.id")
    if query.descending:
        return [column.desc().nulls_last(), run_id.desc()]
    return [column.asc().nulls_last(), run_id.asc()]


def _duration_bound(seconds: float) -> int:
    return min(round(seconds * 1_000_000), _MAX_INTEGER)


def _metadata_condition(key: str, value: str | int | float | bool | None) -> ColumnElement[bool]:
    # Comparing the key as a parameter avoids quoting it in a JSON path, for
    # which SQLite versions follow different rules.
    entry = func.json_each(
        literal_column(f"CASE WHEN {_IS_JSON.format('metadata')} THEN metadata ELSE '{{}}' END")
    ).table_valued("key", "type", "atom", name="entry")
    if value is None:
        matches = entry.c.type == "null"
    elif isinstance(value, bool):
        matches = entry.c.type == ("true" if value else "false")
    elif isinstance(value, str):
        matches = and_(entry.c.type == "text", entry.c.atom == literal(value))
    else:
        matches = and_(entry.c.type.in_(["integer", "real"]), entry.c.atom == literal(value))
    return exists(select(literal(1)).select_from(entry).where(entry.c.key == key, matches))
