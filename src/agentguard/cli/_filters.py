"""Options that select runs, shared by the commands about many runs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from agentguard.cli._common import fail, parse_metadata
from agentguard.core.enums import RunStatus
from agentguard.storage import RunQuery

_PANEL = "Filters"


def _option(*names: str, **settings: Any) -> Any:
    return typer.Option(*names, rich_help_panel=_PANEL, **settings)


Status = Annotated[list[RunStatus] | None, _option("--status", help="Status; repeatable.")]
Framework = Annotated[
    list[str] | None, _option("--framework", help="Framework, such as langgraph; repeatable.")
]
Agent = Annotated[str | None, _option("--agent", help="Exact agent name.")]
AgentContains = Annotated[str | None, _option("--agent-contains", help="Part of the agent name.")]
Since = Annotated[
    str | None, _option("--since", help="Earliest start in ISO 8601; UTC without an offset.")
]
Until = Annotated[str | None, _option("--until", help="Start before this time; same format.")]
MinDuration = Annotated[float | None, _option("--min-duration", help="Seconds.")]
MaxDuration = Annotated[float | None, _option("--max-duration", help="Seconds.")]
Failures = Annotated[
    bool | None,
    _option("--failures/--no-failures", help="Whether the run or a step in it failed."),
]
Tool = Annotated[str | None, _option("--tool", help="Name of a tool which was called.")]
Model = Annotated[str | None, _option("--model", help="Name of a model which was called.")]
Metadata = Annotated[
    list[str] | None,
    _option(
        "--metadata",
        help="KEY=VALUE of run metadata; repeatable. "
        "true, null, and numbers are JSON values; quote them to match text.",
    ),
]


def given_filters(
    status: list[RunStatus] | None,
    framework: list[str] | None,
    agent: str | None,
    agent_contains: str | None,
    since: str | None,
    until: str | None,
    min_duration: float | None,
    max_duration: float | None,
    failures: bool | None,
    tool: str | None,
    model: str | None,
    metadata: list[str] | None,
) -> dict[str, Any]:
    """Return the fields of a query for the options that were given."""
    fields = {
        "statuses": status,
        "frameworks": framework,
        "agent_name": agent,
        "agent_name_contains": agent_contains,
        "started_from": _timestamp(since),
        "started_before": _timestamp(until),
        "min_duration": min_duration,
        "max_duration": max_duration,
        "has_failures": failures,
        "tool_name": tool,
        "model_name": model,
        "metadata": parse_metadata(metadata or [], "metadata filter") or None,
    }
    return {name: value for name, value in fields.items() if value is not None}


def build_query(fields: dict[str, Any]) -> RunQuery:
    try:
        return RunQuery(**fields)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(map(str, error["loc"]))
        fail(f"invalid filter: {where + ': ' if where else ''}{error['msg']}", code=2)


def _timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        fail(f"invalid date: {value}", code=2)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
