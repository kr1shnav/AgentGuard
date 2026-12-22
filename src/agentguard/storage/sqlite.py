"""SQLite implementation of the AgentGuard storage contract."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import UUID

from sqlalchemy import (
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
    insert,
    select,
    update,
)
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool

from agentguard.core.models import AgentRun, Trace, TraceEvent
from agentguard.storage.exceptions import StorageError, StorageNotFoundError


class SQLiteStorageBackend:
    """Persist AgentGuard runs and events in a SQLite database."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._database = str(database)
        engine_kwargs: dict[str, Any] = {"future": True}
        if self._database == ":memory:":
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            engine_kwargs["poolclass"] = StaticPool
            url = "sqlite://"
        else:
            url = self._database
            if not url.startswith("sqlite://"):
                url = f"sqlite:///{Path(self._database).absolute()}"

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
        self._metadata.create_all(self._engine)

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
                values = self._run_values(run)
                with self._engine.begin() as connection:
                    existing = connection.execute(
                        select(self._runs.c.id).where(self._runs.c.id == values["id"])
                    ).first()
                    if existing is None:
                        connection.execute(insert(self._runs).values(values))
                    else:
                        connection.execute(
                            update(self._runs).where(self._runs.c.id == values["id"]).values(values)
                        )
            except (SQLAlchemyError, TypeError, ValueError) as exc:
                raise StorageError(f"failed to save run {run.id}") from exc

    def save_event(self, event: TraceEvent) -> None:
        """Insert one event without changing its recorder-assigned sequence."""
        with self._lock:
            try:
                values = self._event_values(event)
                with self._engine.begin() as connection:
                    if (
                        connection.execute(
                            select(self._runs.c.id).where(self._runs.c.id == values["run_id"])
                        ).first()
                        is None
                    ):
                        raise StorageNotFoundError(f"run {event.run_id} is not stored")
                    connection.execute(insert(self._events).values(values))
            except StorageNotFoundError:
                raise
            except (SQLAlchemyError, TypeError, ValueError) as exc:
                raise StorageError(f"failed to save event {event.id}") from exc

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
                raise StorageError(f"failed to retrieve run {run_id}") from exc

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
                raise StorageError(f"failed to retrieve events for run {run_id}") from exc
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
            except (SQLAlchemyError, ValueError) as exc:
                raise StorageError("failed to list stored runs") from exc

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
                raise StorageError(f"failed to delete run {run_id}") from exc

    def clear(self) -> None:
        """Delete all stored events and runs atomically."""
        with self._lock:
            try:
                with self._engine.begin() as connection:
                    connection.execute(delete(self._events))
                    connection.execute(delete(self._runs))
            except SQLAlchemyError as exc:
                raise StorageError("failed to clear stored history") from exc

    def close(self) -> None:
        """Dispose this backend's engine and release its database resources."""
        with self._lock:
            self._engine.dispose()

    def __enter__(self) -> SQLiteStorageBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _run_exists(self, connection: Any, run_id: UUID) -> bool:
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
