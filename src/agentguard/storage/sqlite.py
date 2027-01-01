"""SQLite implementation of the AgentGuard storage contract."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any, NamedTuple
from uuid import UUID

from sqlalchemy import (
    URL,
    Column,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    insert,
    literal_column,
    select,
    update,
)
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

from agentguard.core.enums import RunStatus
from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage._sqlite_query import (
    DAY,
    INDEXES,
    KNOWN_DURATION,
    framework_name,
    run_conditions,
    run_order,
)
from agentguard.storage.exceptions import (
    StorageError,
    StorageNotFoundError,
    TransientStorageError,
)
from agentguard.storage.locations import database_url
from agentguard.storage.query import (
    DurationSummary,
    EventPosition,
    RunGroup,
    RunPage,
    RunQuery,
    RunStatistics,
)

_logger = logging.getLogger(__name__)

# Primary result codes; the extended codes differ in the higher bits only.
_TRANSIENT_CODES = {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}


def _storage_error(message: str, cause: Exception) -> StorageError:
    """Map a failure to the public exception that tells whether to try again."""
    if _is_transient(cause):
        return TransientStorageError(f"{message}: the database is locked")
    return StorageError(message)


def _is_transient(cause: Exception) -> bool:
    code = getattr(getattr(cause, "orig", None), "sqlite_errorcode", None)
    return code is not None and code & 0xFF in _TRANSIENT_CODES


class _Write(NamedTuple):
    """Rows that are stored together or not at all, and the message if they are not."""

    message: str
    runs: Sequence[dict[str, Any]]
    events: Sequence[dict[str, Any]]

    def error(self, cause: Exception) -> Exception:
        """Return the exception with which the synchronous method would fail."""
        if not isinstance(cause, (SQLAlchemyError, TypeError, ValueError)):
            return cause
        error = _storage_error(self.message, cause)
        error.__cause__ = cause
        return error


class _GroupBuilder:
    """Add up the groups of an aggregation. Durations are in microseconds."""

    def __init__(self) -> None:
        self._statuses: dict[RunStatus, int] = {}
        self._known, self._total = 0, 0.0
        self._shortest: int | None = None
        self._longest: int | None = None

    def add(self, row: Any) -> None:
        status = RunStatus(row.status)
        self._statuses[status] = self._statuses.get(status, 0) + row.runs
        if row.known:
            self._known += row.known
            self._total += row.total
            shortest, longest = self._shortest, self._longest
            self._shortest = row.shortest if shortest is None else min(shortest, row.shortest)
            self._longest = row.longest if longest is None else max(longest, row.longest)

    def fields(self) -> dict[str, Any]:
        duration = DurationSummary()
        if self._shortest is not None and self._longest is not None:
            duration = DurationSummary(
                known=self._known,
                mean_seconds=self._total / self._known / 1_000_000,
                min_seconds=self._shortest / 1_000_000,
                max_seconds=self._longest / 1_000_000,
            )
        return {
            "total": sum(self._statuses.values()),
            "by_status": self._statuses,
            "duration": duration,
        }


class SQLiteStorageBackend:
    """Persist AgentGuard runs and events in a SQLite database.

    ``busy_timeout`` is the time in seconds for which an operation waits while
    another connection locks the database. By default it is five seconds,
    unless a database URL sets ``timeout``.
    """

    def __init__(
        self, database: str | Path = ":memory:", *, busy_timeout: float | None = None
    ) -> None:
        if busy_timeout is not None and not 0 <= busy_timeout < math.inf:
            raise ValueError("busy_timeout must be finite and not negative")
        self._database = str(database)
        connect_args: dict[str, Any] = {}
        if busy_timeout is not None:
            connect_args["timeout"] = busy_timeout
        engine_kwargs: dict[str, Any] = {"future": True, "connect_args": connect_args}
        url: str | URL
        if self._database == ":memory:":
            connect_args["check_same_thread"] = False
            engine_kwargs["poolclass"] = StaticPool
            url = "sqlite://"
        else:
            url = database_url(self._database)

        self._engine = create_engine(url, **engine_kwargs)
        sqlalchemy_event.listen(self._engine, "connect", self._enable_foreign_keys)
        self._metadata = MetaData()
        self._runs = Table(
            "runs",
            self._metadata,
            Column("id", String(36), primary_key=True),
            Column("agent_name", String, nullable=False),
            Column("status", String, nullable=False),
            Column("started_at", String, nullable=True),
            Column("finished_at", String, nullable=True),
            Column("metadata", Text, nullable=False),
        )
        self._events = Table(
            "events",
            self._metadata,
            Column("id", String(36), primary_key=True),
            Column(
                "run_id",
                String(36),
                ForeignKey("runs.id", ondelete="CASCADE"),
                nullable=False,
            ),
            Column("step_id", String(36), nullable=True),
            Column("sequence", Integer, nullable=False),
            Column("event_type", String, nullable=False),
            Column("timestamp", String, nullable=False),
            Column("payload", Text, nullable=False),
            UniqueConstraint("run_id", "sequence", name="uq_events_run_sequence"),
        )
        self._lock = RLock()
        try:
            with self._engine.begin() as connection:
                # Checking first would fail if another process creates them meanwhile.
                for table in self._metadata.sorted_tables:
                    connection.execute(CreateTable(table, if_not_exists=True))
        except SQLAlchemyError as exc:
            self._engine.dispose()
            raise _storage_error("failed to open the database", exc) from exc
        self._create_indexes()

    def _create_indexes(self) -> None:
        """Create missing query indexes if this is possible without waiting.

        They only make queries faster. A database that is read-only or being
        written to is used without them, and the next opening tries again.
        """
        try:
            with self._engine.connect() as connection:
                existing = set(
                    connection.exec_driver_sql(
                        "SELECT name FROM sqlite_master WHERE type = 'index'"
                    ).scalars()
                )
                missing = INDEXES.keys() - existing
                if not missing:
                    return
                timeout = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()
                connection.exec_driver_sql("PRAGMA busy_timeout = 0")
                try:
                    for name in sorted(missing):
                        connection.exec_driver_sql(
                            f"CREATE INDEX IF NOT EXISTS {name} ON {INDEXES[name]}"
                        )
                    connection.commit()
                finally:
                    connection.exec_driver_sql(f"PRAGMA busy_timeout = {timeout}")
        except SQLAlchemyError as exc:
            _logger.debug("query indexes were not created: %s", exc)

    @staticmethod
    def _enable_foreign_keys(dbapi_connection: Any, _: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    def save_run(self, run: AgentRun) -> None:
        """Insert or update a run in one transaction."""
        with self._lock:
            try:
                self._write_rows([self._run_values(run)], [])
            except (SQLAlchemyError, TypeError, ValueError) as exc:
                raise _storage_error(f"failed to save run {run.id}", exc) from exc

    def save_event(self, event: TraceEvent) -> None:
        """Insert one event without changing its recorder-assigned sequence."""
        with self._lock:
            try:
                self._write_rows([], [self._event_values(event)])
            except (SQLAlchemyError, TypeError, ValueError) as exc:
                raise _storage_error(f"failed to save event {event.id}", exc) from exc

    def save_events(self, events: Iterable[TraceEvent]) -> None:
        """Insert events in one transaction: all of them, or none.

        This is much faster than saving them one by one.
        """
        with self._lock:
            try:
                rows = [self._event_values(event) for event in events]
                self._write_rows([], rows)
            except (SQLAlchemyError, TypeError, ValueError) as exc:
                raise _storage_error("failed to save events", exc) from exc

    def _write_rows(
        self, runs: Iterable[Mapping[str, Any]], events: Sequence[dict[str, Any]]
    ) -> None:
        """Write rows in one transaction, runs before events."""
        with self._write_transaction() as connection:
            self._insert_rows(connection, runs, events)

    @contextmanager
    def _write_transaction(self) -> Iterator[Any]:
        with self._engine.begin() as connection:
            # Taking the write lock first makes the checks and the writes atomic.
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            yield connection

    def _insert_rows(
        self,
        connection: Any,
        runs: Iterable[Mapping[str, Any]],
        events: Sequence[dict[str, Any]],
    ) -> None:
        for values in runs:
            existing = connection.execute(
                select(self._runs.c.id).where(self._runs.c.id == values["id"])
            ).first()
            if existing is None:
                connection.execute(insert(self._runs).values(values))
            else:
                connection.execute(
                    update(self._runs).where(self._runs.c.id == values["id"]).values(values)
                )
        for run_id in dict.fromkeys(values["run_id"] for values in events):
            if not self._run_exists(connection, run_id):
                raise StorageNotFoundError(f"run {run_id} is not stored")
        if events:
            connection.execute(insert(self._events), events)

    def _write_group(self, writes: Sequence[_Write]) -> list[Exception | None]:
        """Store writes in order in one transaction, and return the error of each.

        An invalid write does not affect the others. If the transaction as a
        whole fails, nothing is stored and every write has an error. This is
        always so if one of them is a ``TransientStorageError``.
        """
        with self._lock:
            try:
                with self._write_transaction() as connection:
                    events: list[dict[str, Any]] = []
                    for write in writes:
                        if write.runs:
                            self._insert_rows(connection, (), events)
                            self._insert_rows(connection, write.runs, ())
                            events = []
                        events.extend(write.events)
                    self._insert_rows(connection, (), events)
                return [None] * len(writes)
            except Exception as exc:
                if len(writes) == 1 or _is_transient(exc):
                    return [write.error(exc) for write in writes]
            try:
                with self._write_transaction() as connection:
                    return [self._write_separately(connection, write) for write in writes]
            except Exception as exc:
                return [write.error(exc) for write in writes]

    def _write_separately(self, connection: Any, write: _Write) -> Exception | None:
        """Store one write of a transaction, or undo it and return its error."""
        connection.exec_driver_sql("SAVEPOINT one_write")
        error = None
        try:
            self._insert_rows(connection, write.runs, write.events)
        except Exception as exc:
            # SQLite ends the transaction itself after some errors, such as a full disk.
            if _is_transient(exc) or not connection.connection.dbapi_connection.in_transaction:
                raise
            connection.exec_driver_sql("ROLLBACK TO one_write")
            error = write.error(exc)
        connection.exec_driver_sql("RELEASE one_write")
        return error

    def get_run(self, run_id: UUID) -> AgentRun:
        """Return a newly materialized run snapshot."""
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    row = (
                        connection.execute(select(self._runs).where(self._runs.c.id == str(run_id)))
                        .mappings()
                        .first()
                    )
                if row is None:
                    raise StorageNotFoundError(f"run {run_id} is not stored")
                return self._run_from_row(row)
            except StorageNotFoundError:
                raise
            except (SQLAlchemyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise _storage_error(f"failed to retrieve run {run_id}", exc) from exc

    def get_events(self, run_id: UUID) -> tuple[TraceEvent, ...]:
        """Return events in deterministic recorder sequence order."""
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    if not self._run_exists(connection, run_id):
                        raise StorageNotFoundError(f"run {run_id} is not stored")
                    rows = connection.execute(
                        select(self._events)
                        .where(self._events.c.run_id == str(run_id))
                        .order_by(self._events.c.sequence)
                    ).mappings()
                    events = tuple(self._event_from_row(row) for row in rows)
            except StorageNotFoundError:
                raise
            except (SQLAlchemyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise _storage_error(f"failed to retrieve events for run {run_id}", exc) from exc
        return events

    def get_trace(self, run_id: UUID) -> Trace:
        """Return a trace projection containing the run's events."""
        with self._lock:
            self.get_run(run_id)
            return Trace(run_id=run_id, events=list(self.get_events(run_id)))

    def list_run_ids(self) -> tuple[UUID, ...]:
        """Return all stored run IDs in deterministic order."""
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    rows = connection.execute(select(self._runs.c.id).order_by(self._runs.c.id))
                    return tuple(UUID(row.id) for row in rows)
            except (SQLAlchemyError, AttributeError, ValueError) as exc:
                raise _storage_error("failed to list stored runs", exc) from exc

    def query_runs(self, query: RunQuery) -> RunPage:
        """Return one page of matching runs.

        A run whose stored metadata is not a JSON object is returned with empty
        metadata and logged, so that one damaged record does not hide others.
        """
        conditions = run_conditions(query, self._runs, self._events)
        total = select(func.count()).select_from(self._runs).where(*conditions)
        page = (
            select(self._runs)
            .where(*conditions)
            .order_by(*run_order(query))
            .limit(query.limit)
            .offset(query.offset)
        )
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    # The driver does not open a transaction for reads, and
                    # without one a writer could commit between the statements.
                    connection.exec_driver_sql("BEGIN")
                    count = connection.execute(total).scalar_one()
                    rows = connection.execute(page).mappings().all() if count > query.offset else ()
                runs = tuple(self._run_from_row(self._readable(row)) for row in rows)
            except (SQLAlchemyError, AttributeError, TypeError, ValueError) as exc:
                raise _storage_error("failed to query runs", exc) from exc
        return RunPage(runs=runs, total=count, limit=query.limit, offset=query.offset)

    def run_statistics(self, query: RunQuery) -> RunStatistics:
        """Return figures of all matching runs, computed in the database."""
        framework, day = framework_name(), literal_column(DAY)
        duration: Any = literal_column(KNOWN_DURATION)
        groups = (
            select(
                self._runs.c.status,
                framework.label("framework"),
                day.label("day"),
                func.count().label("runs"),
                func.count(duration).label("known"),
                func.total(duration).label("total"),
                func.min(duration).label("shortest"),
                func.max(duration).label("longest"),
            )
            .where(*run_conditions(query, self._runs, self._events))
            .group_by(self._runs.c.status, framework, day)
        )
        every = _GroupBuilder()
        frameworks: dict[str | None, _GroupBuilder] = {}
        days: dict[int | None, _GroupBuilder] = {}
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    rows = connection.execute(groups).all()
                for row in rows:
                    every.add(row)
                    frameworks.setdefault(row.framework, _GroupBuilder()).add(row)
                    days.setdefault(row.day, _GroupBuilder()).add(row)
            except (SQLAlchemyError, ValueError) as exc:
                raise _storage_error("failed to count runs", exc) from exc
        in_order = sorted(days, key=lambda day: (day is None, day or 0))
        return RunStatistics(
            **every.fields(),
            by_framework={name: RunGroup(**item.fields()) for name, item in frameworks.items()},
            by_day={
                None if day is None else date(1970, 1, 1) + timedelta(days=day): RunGroup(
                    **days[day].fields()
                )
                for day in in_order
            },
        )

    def event_position(self, run_id: UUID) -> EventPosition:
        """Return the number and the last sequence of the stored events of a run."""
        events = select(func.count(), func.max(self._events.c.sequence)).where(
            self._events.c.run_id == str(run_id)
        )
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    count, last = connection.execute(events).one()
                    known = count or self._run_exists(connection, run_id)
            except SQLAlchemyError as exc:
                raise _storage_error(f"failed to count events of run {run_id}", exc) from exc
        if not known:
            raise StorageNotFoundError(f"run {run_id} is not stored")
        return EventPosition(count=count, last_sequence=last)

    def iter_events(
        self, run_id: UUID, *, after_sequence: int = -1, batch_size: int = 500
    ) -> Iterator[TraceEvent]:
        """Iterate over events in batches, without a lock between them."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with self._lock:
            try:
                with self._engine.connect() as connection:
                    known = self._run_exists(connection, run_id)
            except SQLAlchemyError as exc:
                raise _storage_error(f"failed to retrieve events for run {run_id}", exc) from exc
        if not known:
            raise StorageNotFoundError(f"run {run_id} is not stored")
        return self._event_batches(run_id, after_sequence, batch_size)

    def _event_batches(
        self, run_id: UUID, after_sequence: int, batch_size: int
    ) -> Iterator[TraceEvent]:
        while True:
            with self._lock:
                try:
                    with self._engine.connect() as connection:
                        rows = connection.execute(
                            select(self._events)
                            .where(
                                self._events.c.run_id == str(run_id),
                                self._events.c.sequence > after_sequence,
                            )
                            .order_by(self._events.c.sequence)
                            .limit(batch_size)
                        ).mappings()
                        events = [self._event_from_row(row) for row in rows]
                        last = len(events) < batch_size
                        deleted = last and not self._run_exists(connection, run_id)
                except (SQLAlchemyError, TypeError, ValueError) as exc:
                    raise _storage_error(
                        f"failed to retrieve events for run {run_id}", exc
                    ) from exc
            if deleted:
                raise StorageNotFoundError(f"run {run_id} was deleted while it was read")
            yield from events
            if last:
                return
            after_sequence = events[-1].sequence

    def delete_run(self, run_id: UUID) -> None:
        """Delete a run and its events atomically."""
        with self._lock:
            try:
                with self._engine.begin() as connection:
                    result = connection.execute(
                        delete(self._runs).where(self._runs.c.id == str(run_id))
                    )
                    if result.rowcount == 0:
                        raise StorageNotFoundError(f"run {run_id} is not stored")
            except StorageNotFoundError:
                raise
            except SQLAlchemyError as exc:
                raise _storage_error(f"failed to delete run {run_id}", exc) from exc

    def clear(self) -> None:
        """Delete all stored events and runs atomically."""
        with self._lock:
            try:
                with self._engine.begin() as connection:
                    connection.execute(delete(self._events))
                    connection.execute(delete(self._runs))
            except SQLAlchemyError as exc:
                raise _storage_error("failed to clear stored history", exc) from exc

    def close(self) -> None:
        """Dispose this backend's engine and release its database resources."""
        with self._lock:
            self._engine.dispose()

    def __enter__(self) -> SQLiteStorageBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _run_exists(self, connection: Any, run_id: UUID | str) -> bool:
        return (
            connection.execute(
                select(self._runs.c.id).where(self._runs.c.id == str(run_id))
            ).first()
            is not None
        )

    @staticmethod
    def _run_values(run: AgentRun) -> dict[str, Any]:
        return {
            "id": str(run.id),
            "agent_name": run.agent_name,
            "status": run.status.value,
            "started_at": SQLiteStorageBackend._serialize_datetime(run.started_at),
            "finished_at": SQLiteStorageBackend._serialize_datetime(run.finished_at),
            "metadata": SQLiteStorageBackend._serialize_json(run.metadata),
        }

    @staticmethod
    def _event_values(event: TraceEvent) -> dict[str, Any]:
        return {
            "id": str(event.id),
            "run_id": str(event.run_id),
            "step_id": str(event.step_id) if event.step_id is not None else None,
            "sequence": event.sequence,
            "event_type": event.event_type,
            "timestamp": SQLiteStorageBackend._serialize_datetime(event.timestamp),
            "payload": SQLiteStorageBackend._serialize_json(event.payload),
        }

    @staticmethod
    def _serialize_datetime(value: datetime | None) -> str | None:
        return value.isoformat() if value is not None else None

    @staticmethod
    def _serialize_json(value: Any) -> str:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _readable(row: Any) -> dict[str, Any]:
        """Return a run row, replacing metadata that is not a JSON object."""
        values = dict(row)
        try:
            readable = isinstance(json.loads(values["metadata"]), dict)
        except (TypeError, ValueError):
            readable = False
        if not readable:
            _logger.warning("stored metadata of run %s is not a JSON object", values["id"])
            values["metadata"] = "{}"
        return values

    @staticmethod
    def _run_from_row(row: Any) -> AgentRun:
        return AgentRun(
            id=UUID(row["id"]),
            agent_name=row["agent_name"],
            status=row["status"],
            started_at=SQLiteStorageBackend._deserialize_datetime(row["started_at"]),
            finished_at=SQLiteStorageBackend._deserialize_datetime(row["finished_at"]),
            metadata=json.loads(row["metadata"]),
        )

    @staticmethod
    def _event_from_row(row: Any) -> TraceEvent:
        return TraceEvent(
            id=UUID(row["id"]),
            run_id=UUID(row["run_id"]),
            step_id=UUID(row["step_id"]) if row["step_id"] is not None else None,
            sequence=row["sequence"],
            event_type=row["event_type"],
            timestamp=SQLiteStorageBackend._deserialize_datetime(row["timestamp"]),
            payload=json.loads(row["payload"]),
        )

    @staticmethod
    def _deserialize_datetime(value: str | None) -> datetime | None:
        return datetime.fromisoformat(value) if value is not None else None
