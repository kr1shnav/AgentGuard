"""Export of traces to JSON and JSON Lines, and reading them back.

Both formats contain the same records. The run and its events are
authoritative; spans, metrics, failures, and issues are derived from them and
included for consumers without AgentGuard.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import takewhile
from typing import Any, TextIO, TypeVar
from uuid import UUID

from pydantic import BaseModel, ValidationError

from agentguard.core.models import AgentRun, TraceEvent
from agentguard.observability.failures import diagnose
from agentguard.observability.loading import iter_run_events
from agentguard.observability.metrics import compute_metrics
from agentguard.observability.pricing import PricingTable, ReportedCost
from agentguard.observability.trace import RunTrace, TraceBuilder, build_trace
from agentguard.storage.protocol import StorageBackend

SCHEMA = "agentguard.trace"
SCHEMA_VERSION = 1


_Record = TypeVar("_Record", AgentRun, TraceEvent)


class ExportFormat(StrEnum):
    """Formats of an exported trace."""

    JSON = "json"
    JSONL = "jsonl"


class ExportError(ValueError):
    """An export cannot be read."""


@dataclass(frozen=True, slots=True)
class ExportedTrace:
    """The authoritative part of an export.

    ``events`` is ``None`` if the export was written without events, and
    ``has_content`` is false if inputs, outputs, and messages were left out.
    """

    run: AgentRun
    events: tuple[TraceEvent, ...] | None
    has_content: bool

    def trace(self) -> RunTrace:
        """Derive the trace again.

        Raises:
            ExportError: If the export has no events.
        """
        if self.events is None:
            raise ExportError("the export contains no events")
        return build_trace(self.run, self.events)


def write_trace(
    storage: StorageBackend,
    run_id: UUID,
    output: TextIO,
    *,
    format: ExportFormat | str = ExportFormat.JSON,
    include_events: bool = True,
    include_content: bool = True,
    pricing: PricingTable | None = None,
) -> None:
    """Write a stored run to a text stream.

    Events are read twice and never held in memory together, provided that the
    storage supports reading in batches. Without ``include_content`` only known
    descriptive fields remain: names, IDs of steps, kinds, times, usage, cost,
    and error types. Run metadata is then reduced in the same way.

    Raises:
        StorageNotFoundError: If the run is not stored.
    """
    format = ExportFormat(format)
    run = storage.get_run(run_id)
    if not include_content:
        run = without_content(run)

    def events() -> Iterator[TraceEvent]:
        for event in iter_run_events(storage, run_id):
            yield event if include_content else without_content(event)

    builder = TraceBuilder(run)
    last = -1
    for event in events():
        builder.add(event)
        last = event.sequence
    trace = builder.build()
    # Events recorded since the first pass are not part of the derived records.
    second_pass = takewhile(lambda event: event.sequence <= last, events())

    header = {
        "schema": SCHEMA,
        "version": SCHEMA_VERSION,
        "includes_events": include_events,
        "includes_content": include_content,
    }
    single = {
        "run": run,
        "trace": {
            "framework": trace.framework,
            **trace.model_dump(mode="json", include={"event_count", "started_at", "ended_at"}),
            "run_duration": _data(trace.run_duration),
            "trace_duration": _data(trace.trace_duration),
        },
        "metrics": compute_metrics(trace, pricing),
        "failures": diagnose(trace),
    }
    lists: dict[str, Iterator[BaseModel]] = {
        "issues": iter(trace.issues),
        "spans": iter(trace.spans),
    }
    if include_events:
        lists["events"] = second_pass
    write = _write_json if format is ExportFormat.JSON else _write_lines
    write(output.write, header, single, lists)


def read_trace(source: TextIO) -> ExportedTrace:
    """Read an export in either format from a text stream.

    Raises:
        ExportError: If it is not a complete export of a supported version.
    """
    first = source.readline()
    try:
        header = json.loads(first)
    except (ValueError, RecursionError):
        header = None
    try:
        if isinstance(header, dict) and header.get("record") == "header":
            _check_header(header)
            return _read_lines(source, header)
        document = json.loads(first + source.read())
        if not isinstance(document, dict):
            raise ExportError("not an exported trace")
        _check_header(document)
        return _exported(document, document["run"], document["trace"], document.get("events"))
    except ExportError:
        raise
    except KeyError as error:
        raise ExportError(f"the export has no {error}") from error
    except ValidationError as error:
        # The message of a validation error quotes the content.
        details = error.errors(include_url=False, include_input=False)[0]
        where = ".".join(map(str, details["loc"]))
        raise ExportError(f"invalid {error.title} in export: {where}: {details['msg']}") from None
    except (ValueError, TypeError, AttributeError, RecursionError) as error:
        raise ExportError("the export is damaged or not JSON") from error


_Write = Callable[[str], Any]


def _write_json(
    write: _Write,
    header: Mapping[str, Any],
    single: Mapping[str, Any],
    lists: Mapping[str, Iterator[BaseModel]],
) -> None:
    write("{\n")
    write(",\n".join(f"{_dumps(k)}: {_dumps(v)}" for k, v in {**header, **single}.items()))
    for name, items in lists.items():
        write(f",\n{_dumps(name)}: [")
        separator = "\n"
        for item in items:
            write(separator + _dumps(item))
            separator = ",\n"
        write("\n]")
    write("\n}\n")


def _write_lines(
    write: _Write,
    header: Mapping[str, Any],
    single: Mapping[str, Any],
    lists: Mapping[str, Iterator[BaseModel]],
) -> None:
    write(_dumps({"record": "header", **header}) + "\n")
    for name, value in single.items():
        write(_dumps({"record": name, "data": _data(value)}) + "\n")
    for name, items in lists.items():
        for item in items:
            write(_dumps({"record": name.removesuffix("s"), "data": _data(item)}) + "\n")
    write(_dumps({"record": "end"}) + "\n")


def _read_lines(source: TextIO, header: Mapping[str, Any]) -> ExportedTrace:
    single: dict[str, Any] = {}
    events: list[TraceEvent] = []
    ended = False
    for line in source:
        if not line.strip():
            continue
        if ended:
            raise ExportError("the export continues after its end")
        record = json.loads(line)
        kind = record["record"]
        if kind == "event":
            # Parsed at once, because models need less memory than JSON objects.
            events.append(TraceEvent.model_validate(record["data"]))
        elif kind == "end":
            ended = True
        elif kind in ("run", "trace"):
            single[kind] = record["data"]
    if not ended:
        raise ExportError("the export is incomplete")
    return _exported(
        header, single["run"], single["trace"], events if header["includes_events"] else None
    )


def _check_header(header: Mapping[str, Any]) -> None:
    if header.get("schema") != SCHEMA:
        raise ExportError("not an exported trace")
    if header.get("version") != SCHEMA_VERSION:
        raise ExportError(f"unsupported version: {header.get('version')!r}")


def _exported(
    header: Mapping[str, Any], run: Any, trace: Mapping[str, Any], events: Any
) -> ExportedTrace:
    if header["includes_events"] != (events is not None):
        raise ExportError("the export is incomplete")
    if events is not None:
        events = tuple(TraceEvent.model_validate(event) for event in events)
        if len(events) != trace["event_count"]:
            raise ExportError("the number of events does not match")
    return ExportedTrace(AgentRun.model_validate(run), events, bool(header["includes_content"]))


def _data(value: Any) -> Any:
    if not isinstance(value, BaseModel):
        return value
    try:
        return value.model_dump(mode="json")
    except ValueError:
        # Pydantic limits the nesting of the free-form fields, unlike storage.
        free = {
            name: getattr(value, name)
            for name in ("payload", "metadata", "attributes")
            if name in type(value).model_fields
        }
        return {**value.model_dump(mode="json", exclude=set(free)), **free}


def _dumps(value: Any) -> str:
    # ASCII output is valid in any encoding of the stream.
    value = _data(value)
    try:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite(value), separators=(",", ":"), allow_nan=False)


def _finite(value: Any) -> Any:
    """Replace NaN and infinity, which JSON does not have, with null."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _text(value: Any) -> Any:
    return value if isinstance(value, str) else None


def _flag(value: Any) -> Any:
    return value if isinstance(value, bool) else None


def _number(value: Any) -> Any:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _numbers(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return _number(value)
    kept = {key: _number(item) for key, item in value.items()}
    kept |= {k: _numbers(v) for k, v in value.items() if isinstance(v, Mapping)}
    return {key: item for key, item in kept.items() if item is not None}


def _cost(value: Any) -> Any:
    return _data(ReportedCost.from_payload(value))


_TIMING = {"duration_seconds": _number, "time_to_first_token_seconds": _number}
# What remains without content. Unlisted fields are left out, so that content
# which an integration adds later is not exported by mistake.
_RUN_METADATA = {"framework": _text, "timing": _TIMING}
_PAYLOAD = {
    "name": _text,
    "step_kind": _text,
    "parent_step_id": _text,
    "agent": _text,
    "model": {"name": _text, "provider": _text},
    "usage": _numbers,
    "cost": _cost,
    "timing": _TIMING,
    "error": {"type": _text, "category": _text},
    "source": {"framework": _text},
    "guardrail": {"triggered": _flag},
    "cached": _flag,
    "handled": _flag,
    "control_flow": _flag,
}


def without_content(record: _Record) -> _Record:
    """Return a copy of a run or an event with known descriptive fields only.

    Names, IDs of steps, kinds, times, usage, cost, and error types remain.
    Inputs, outputs, error messages, and custom metadata do not.
    """
    if isinstance(record, AgentRun):
        return record.model_copy(update={"metadata": _select(record.metadata, _RUN_METADATA)})
    return record.model_copy(update={"payload": _select(record.payload, _PAYLOAD)})


def _select(value: Any, allowed: Any) -> Any:
    if callable(allowed):
        return allowed(value)
    if not isinstance(value, Mapping):
        return None
    kept = {key: _select(value[key], rule) for key, rule in allowed.items() if key in value}
    return {key: item for key, item in kept.items() if item is not None}


__all__ = [
    "SCHEMA",
    "SCHEMA_VERSION",
    "ExportError",
    "ExportFormat",
    "ExportedTrace",
    "read_trace",
    "without_content",
    "write_trace",
]
