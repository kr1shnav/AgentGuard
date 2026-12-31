"""Storage of evaluations and baselines, next to the traces in the same database."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict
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
    func,
    insert,
    select,
    update,
)
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

from agentguard.config import IN_MEMORY_DATABASE_URL, StorageConfig
from agentguard.evaluation.results import EvaluatedCase, Evaluation
from agentguard.storage.exceptions import StorageError, StorageNotFoundError
from agentguard.storage.factory import _prepared_database
from agentguard.storage.locations import database_url
from agentguard.storage.sqlite import SQLiteStorageBackend, _storage_error
from agentguard.testing import CaseStatus

_BATCH_SIZE = 100
_MAX_INTEGER = 2**63 - 1

_metadata = MetaData()
_evaluations = Table(
    "evaluations",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("name", String, nullable=False),
    # In UTC with a fixed number of digits, so that the text can be sorted.
    Column("started_at", String, nullable=False),
    Column("finished_at", String, nullable=True),
    Column("info", Text, nullable=False),
    Column("summary", Text, nullable=False),
)
_cases = Table(
    "evaluation_cases",
    _metadata,
    Column(
        "evaluation_id",
        String(36),
        ForeignKey("evaluations.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("position", Integer, primary_key=True),
    Column("case_id", String, nullable=False),
    Column("status", String, nullable=False),
    Column("result", Text, nullable=False),
    UniqueConstraint("evaluation_id", "case_id", name="uq_evaluation_cases_case"),
)
_baselines = Table(
    "evaluation_baselines",
    _metadata,
    Column("name", String, primary_key=True),
    Column("evaluation_id", String(36), ForeignKey("evaluations.id"), nullable=False),
)


class CasePage(BaseModel):
    """Cases with their positions, and the number of all matches."""

    model_config = ConfigDict(frozen=True)

    cases: tuple[tuple[int, EvaluatedCase], ...]
    total: int
    limit: int
    offset: int


class CaseReference(BaseModel):
    """Where a run was evaluated."""

    model_config = ConfigDict(frozen=True)

    evaluation_id: UUID
    evaluation_name: str
    started_at: datetime
    case_id: str
    position: int
    status: CaseStatus


@runtime_checkable
class EvaluationStore(Protocol):
    """Persistence of evaluations. An evaluation is started, given cases, and finished.

    Methods raise ``StorageNotFoundError`` for an unknown evaluation or baseline,
    ``TransientStorageError`` if repeating the call may help, and ``StorageError``
    if the operation is refused or failed. A failed operation has no effect.
    """

    def start(self, evaluation: Evaluation) -> None:
        """Store a new evaluation without cases."""

    def add_cases(self, evaluation_id: UUID, cases: Sequence[EvaluatedCase]) -> None:
        """Append all of the cases or none. A case ID can occur only once."""

    def finish(self, evaluation: Evaluation) -> None:
        """Store the summary and the end. The evaluation cannot be changed afterwards."""

    def get(self, evaluation_id: UUID) -> Evaluation:
        """Return an evaluation without its cases."""

    def iter_cases(
        self, evaluation_id: UUID, statuses: Iterable[CaseStatus] | None = None
    ) -> Iterator[EvaluatedCase]:
        """Iterate over the cases in their order, only those with one of the statuses if given."""

    def list(
        self, limit: int = 50, offset: int = 0, name: str | None = None
    ) -> tuple[Evaluation, ...]:
        """Return evaluations, the latest first."""

    def delete(self, evaluation_id: UUID) -> None:
        """Delete an evaluation with its cases. A baseline is refused."""

    def set_baseline(self, name: str, evaluation_id: UUID) -> None:
        """Give a complete evaluation a name, which another evaluation then loses."""

    def get_baseline(self, name: str) -> Evaluation:
        """Return the evaluation with this name."""

    def list_baselines(self) -> dict[str, UUID]:
        """Return the evaluation ID of each baseline, sorted by name."""

    def delete_baseline(self, name: str) -> None:
        """Remove the name. The evaluation is kept."""

    def resolve(self, text: str) -> Evaluation:
        """Return the evaluation with this ID or baseline name."""

    def close(self) -> None:
        """Release the resources of the store."""


class SQLiteEvaluationStore:
    """Persist evaluations in a SQLite database, which can be that of the traces.

    ``database`` is a path, a ``sqlite://`` URL, or ``":memory:"``. The store has
    tables of its own and does not use those of the traces. An in-memory store
    is not shared with any other object.
    """

    def __init__(self, database: str | Path = ":memory:") -> None:
        url, options = str(database), {}
        if url in (":memory:", "sqlite://", IN_MEMORY_DATABASE_URL):
            # Every thread must see the same database.
            url = "sqlite://"
            options = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        self._lock = RLock()
        self._engine = create_engine(database_url(url), **options)
        sqlalchemy_event.listen(self._engine, "connect", SQLiteStorageBackend._enable_foreign_keys)
        try:
            with self._engine.begin() as connection:
                for table in _metadata.sorted_tables:
                    connection.execute(CreateTable(table, if_not_exists=True))
        except SQLAlchemyError as exc:
            self._engine.dispose()
            raise _storage_error("failed to open the database", exc) from exc

    def start(self, evaluation: Evaluation) -> None:
        if evaluation.finished_at is not None:
            raise ValueError("a new evaluation cannot be finished already")
        info = evaluation.info
        with self._transaction(f"failed to start evaluation {info.id}") as connection:
            values = {
                "id": str(info.id),
                "name": info.name,
                "started_at": _sortable(info.started_at),
                "info": _to_json(info),
                "summary": _to_json(evaluation.summary),
            }
            try:
                connection.execute(insert(_evaluations).values(values))
            except IntegrityError as exc:
                raise StorageError(f"evaluation {info.id} is already stored") from exc

    def add_cases(self, evaluation_id: UUID, cases: Sequence[EvaluatedCase]) -> None:
        message = f"failed to save cases of evaluation {evaluation_id}"
        with _errors(message):
            # Before the transaction, to keep it short.
            rows = [
                {
                    "evaluation_id": str(evaluation_id),
                    "case_id": case.result.case_id,
                    "status": case.status.value,
                    "result": _to_json(case),
                }
                for case in cases
            ]
        with self._transaction(message) as connection:
            self._check_unfinished(connection, evaluation_id)
            last = connection.execute(
                select(func.max(_cases.c.position)).where(
                    _cases.c.evaluation_id == str(evaluation_id)
                )
            ).scalar_one()
            start = 0 if last is None else last + 1
            for position, row in enumerate(rows, start=start):
                try:
                    connection.execute(insert(_cases).values(position=position, **row))
                except IntegrityError as exc:
                    raise StorageError(
                        f"{message}: there already is a result of case {row['case_id']!r}"
                    ) from exc

    def finish(self, evaluation: Evaluation) -> None:
        if evaluation.finished_at is None:
            raise ValueError("the evaluation has no finished_at")
        evaluation_id = evaluation.info.id
        with self._transaction(f"failed to finish evaluation {evaluation_id}") as connection:
            self._check_unfinished(connection, evaluation_id)
            stored = connection.execute(
                select(func.count())
                .select_from(_cases)
                .where(_cases.c.evaluation_id == str(evaluation_id))
            ).scalar_one()
            if stored != evaluation.summary.cases.total:
                raise StorageError(
                    f"the summary of evaluation {evaluation_id} covers "
                    f"{evaluation.summary.cases.total} cases, but {stored} are stored"
                )
            connection.execute(
                update(_evaluations)
                .where(_evaluations.c.id == str(evaluation_id))
                .values(
                    finished_at=evaluation.finished_at.isoformat(),
                    summary=_to_json(evaluation.summary),
                )
            )

    def get(self, evaluation_id: UUID) -> Evaluation:
        with self._reading(f"failed to read evaluation {evaluation_id}") as connection:
            return self._get(connection, evaluation_id)

    def iter_cases(
        self, evaluation_id: UUID, statuses: Iterable[CaseStatus] | None = None
    ) -> Iterator[EvaluatedCase]:
        conditions = [_cases.c.evaluation_id == str(evaluation_id)]
        if statuses is not None:
            conditions.append(_cases.c.status.in_([CaseStatus(item).value for item in statuses]))
        message = f"failed to read cases of evaluation {evaluation_id}"
        with self._reading(message) as connection:
            self._check_exists(connection, evaluation_id)
        return self._case_batches(evaluation_id, conditions, message)

    def _case_batches(
        self, evaluation_id: UUID, conditions: Sequence[Any], message: str
    ) -> Iterator[EvaluatedCase]:
        position = -1
        while True:
            with self._reading(message) as connection:
                rows = connection.execute(
                    select(_cases.c.position, _cases.c.result)
                    .where(*conditions, _cases.c.position > position)
                    .order_by(_cases.c.position)
                    .limit(_BATCH_SIZE)
                ).all()
                last = len(rows) < _BATCH_SIZE
                if last:
                    # Without this, a deletion would look like the end.
                    self._check_exists(connection, evaluation_id)
            for row in rows:
                with _errors(message):
                    case = EvaluatedCase.model_validate(json.loads(row.result))
                yield case
            if last:
                return
            position = rows[-1].position

    def page_cases(
        self,
        evaluation_id: UUID,
        statuses: Iterable[CaseStatus] | None = None,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> CasePage:
        """Return one page of cases with their positions, and the number of all matches."""
        _check_page(limit, offset)
        conditions = [_cases.c.evaluation_id == str(evaluation_id)]
        if statuses is not None:
            conditions.append(_cases.c.status.in_([CaseStatus(item).value for item in statuses]))
        message = f"failed to read cases of evaluation {evaluation_id}"
        with self._reading(message) as connection:
            connection.exec_driver_sql("BEGIN")  # The total and the page describe one state.
            self._check_exists(connection, evaluation_id)
            total = connection.execute(
                select(func.count()).select_from(_cases).where(*conditions)
            ).scalar_one()
            rows = connection.execute(
                select(_cases.c.position, _cases.c.result)
                .where(*conditions)
                .order_by(_cases.c.position)
                .limit(limit)
                .offset(offset)
            ).all()
            cases = tuple(
                (row.position, EvaluatedCase.model_validate(json.loads(row.result))) for row in rows
            )
        return CasePage(cases=cases, total=total, limit=limit, offset=offset)

    def get_case(self, evaluation_id: UUID, position: int) -> EvaluatedCase:
        """Return the case at a position, which counts from zero."""
        message = f"failed to read case {position} of evaluation {evaluation_id}"
        with self._reading(message) as connection:
            self._check_exists(connection, evaluation_id)
            result = connection.execute(
                select(_cases.c.result).where(
                    _cases.c.evaluation_id == str(evaluation_id), _cases.c.position == position
                )
            ).scalar()
            if result is None:
                raise StorageNotFoundError(f"evaluation {evaluation_id} has no case {position}")
            return EvaluatedCase.model_validate(json.loads(result))

    def find_run(self, run_id: UUID, limit: int = 50) -> tuple[CaseReference, ...]:
        """Return where a run was evaluated, the latest evaluation first.

        This reads all stored cases, because runs are not indexed.
        """
        _check_page(limit, 0)
        stored = func.json_extract(_cases.c.result, "$.result.run_id")
        query = (
            select(
                _evaluations.c.id,
                _evaluations.c.name,
                _evaluations.c.started_at,
                _cases.c.case_id,
                _cases.c.position,
                _cases.c.status,
            )
            .join(_cases, _cases.c.evaluation_id == _evaluations.c.id)
            # A plain search is much faster than reading every document as JSON.
            .where(func.instr(_cases.c.result, str(run_id)) > 0, stored == str(run_id))
            .order_by(_evaluations.c.started_at.desc(), _evaluations.c.id, _cases.c.position)
            .limit(limit)
        )
        with self._reading(f"failed to find the evaluations of run {run_id}") as connection:
            return tuple(
                CaseReference(
                    evaluation_id=row.id,
                    evaluation_name=row.name,
                    started_at=row.started_at,
                    case_id=row.case_id,
                    position=row.position,
                    status=row.status,
                )
                for row in connection.execute(query)
            )

    def count(self, name: str | None = None) -> int:
        """Return the number of evaluations, all of them or those with a name."""
        query = select(func.count()).select_from(_evaluations)
        if name is not None:
            query = query.where(_evaluations.c.name == name)
        with self._reading("failed to count evaluations") as connection:
            return connection.execute(query).scalar_one()

    def list(
        self, limit: int = 50, offset: int = 0, name: str | None = None
    ) -> tuple[Evaluation, ...]:
        _check_page(limit, offset)
        query = select(_evaluations).order_by(
            _evaluations.c.started_at.desc(), _evaluations.c.id.desc()
        )
        if name is not None:
            query = query.where(_evaluations.c.name == name)
        with self._reading("failed to list evaluations") as connection:
            rows = connection.execute(query.limit(limit).offset(offset)).all()
        return tuple(_evaluation(row) for row in rows)

    def delete(self, evaluation_id: UUID) -> None:
        with self._transaction(f"failed to delete evaluation {evaluation_id}") as connection:
            self._check_exists(connection, evaluation_id)
            name = connection.execute(
                select(_baselines.c.name)
                .where(_baselines.c.evaluation_id == str(evaluation_id))
                .order_by(_baselines.c.name)
            ).scalar()
            if name is not None:
                raise StorageError(f"evaluation {evaluation_id} is the baseline {name!r}")
            connection.execute(delete(_evaluations).where(_evaluations.c.id == str(evaluation_id)))

    def set_baseline(self, name: str, evaluation_id: UUID) -> None:
        """Give a complete evaluation a name, which another evaluation then loses.

        Raises:
            ValueError: If the name is not printable or could be an ID.
        """
        _check_name(name)
        with self._transaction(f"failed to set the baseline {name!r}") as connection:
            if not self._get(connection, evaluation_id).is_complete:
                raise StorageError(
                    f"evaluation {evaluation_id} is not complete and cannot be a baseline"
                )
            values = {"evaluation_id": str(evaluation_id)}
            connection.execute(
                sqlite_insert(_baselines)
                .values(name=name, **values)
                .on_conflict_do_update(index_elements=[_baselines.c.name], set_=values)
            )

    def get_baseline(self, name: str) -> Evaluation:
        with self._reading(f"failed to read the baseline {name!r}") as connection:
            row = connection.execute(
                select(_evaluations)
                .join(_baselines, _baselines.c.evaluation_id == _evaluations.c.id)
                .where(_baselines.c.name == name)
            ).first()
        if row is None:
            raise StorageNotFoundError(f"there is no baseline {name!r}")
        return _evaluation(row)

    def list_baselines(self) -> dict[str, UUID]:
        with self._reading("failed to list baselines") as connection:
            rows = connection.execute(select(_baselines).order_by(_baselines.c.name)).all()
            return {row.name: UUID(row.evaluation_id) for row in rows}

    def delete_baseline(self, name: str) -> None:
        with self._transaction(f"failed to delete the baseline {name!r}") as connection:
            result = connection.execute(delete(_baselines).where(_baselines.c.name == name))
            if result.rowcount == 0:
                raise StorageNotFoundError(f"there is no baseline {name!r}")

    def resolve(self, text: str) -> Evaluation:
        evaluation_id = _as_uuid(text)
        return self.get_baseline(text) if evaluation_id is None else self.get(evaluation_id)

    def close(self) -> None:
        with self._lock:
            self._engine.dispose()

    def __enter__(self) -> SQLiteEvaluationStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def _reading(self, message: str) -> Iterator[Any]:
        with self._lock, _errors(message), self._engine.connect() as connection:
            yield connection

    @contextmanager
    def _transaction(self, message: str) -> Iterator[Any]:
        with self._lock, _errors(message), self._engine.begin() as connection:
            # Taking the write lock first makes the checks and the writes atomic.
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            yield connection

    @staticmethod
    def _get(connection: Any, evaluation_id: UUID) -> Evaluation:
        row = connection.execute(
            select(_evaluations).where(_evaluations.c.id == str(evaluation_id))
        ).first()
        if row is None:
            raise _not_stored(evaluation_id)
        return _evaluation(row)

    @staticmethod
    def _check_exists(connection: Any, evaluation_id: UUID) -> Any:
        """Return the ID and the end of a stored evaluation."""
        row = connection.execute(
            select(_evaluations.c.id, _evaluations.c.finished_at).where(
                _evaluations.c.id == str(evaluation_id)
            )
        ).first()
        if row is None:
            raise _not_stored(evaluation_id)
        return row

    def _check_unfinished(self, connection: Any, evaluation_id: UUID) -> None:
        if self._check_exists(connection, evaluation_id).finished_at is not None:
            raise StorageError(f"evaluation {evaluation_id} is already finished")


def create_evaluation_store(config: StorageConfig | None = None) -> SQLiteEvaluationStore:
    """Open the evaluations in the configured database, which is that of the traces."""
    return SQLiteEvaluationStore(_prepared_database(config))


@contextmanager
def _errors(message: str) -> Iterator[None]:
    """Map failures of the database and unusable documents to storage errors."""
    try:
        yield
    except (SQLAlchemyError, TypeError, ValueError, RecursionError) as exc:
        raise _storage_error(message, exc) from exc


def _check_page(limit: int, offset: int) -> None:
    if not 1 <= limit <= _MAX_INTEGER or not 0 <= offset <= _MAX_INTEGER:
        raise ValueError("limit must be positive and offset not negative")


def _not_stored(evaluation_id: UUID) -> StorageNotFoundError:
    return StorageNotFoundError(f"evaluation {evaluation_id} is not stored")


def _evaluation(row: Any) -> Evaluation:
    with _errors(f"stored evaluation {row.id} is not readable"):
        return Evaluation.model_validate(
            {
                "info": json.loads(row.info),
                "summary": json.loads(row.summary),
                "finished_at": row.finished_at,
            }
        )


def _to_json(model: BaseModel) -> str:
    # Escaping keeps texts that are not valid Unicode, which agents can produce.
    return json.dumps(model.model_dump(mode="json"), separators=(",", ":"))


def _sortable(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _as_uuid(text: str) -> UUID | None:
    try:
        return UUID(text)
    except ValueError:
        return None


def _check_name(name: str) -> None:
    if not name.isprintable() or name != name.strip() or not 0 < len(name) <= 200:
        raise ValueError(
            "a baseline name must be 1 to 200 printable characters without spaces around them"
        )
    if _as_uuid(name) is not None:
        raise ValueError("a baseline name must not be a UUID")


__all__ = [
    "CasePage",
    "CaseReference",
    "EvaluationStore",
    "SQLiteEvaluationStore",
    "create_evaluation_store",
]
