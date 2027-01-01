"""Finding a run or an evaluation from what the user typed."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from uuid import UUID

from agentguard.cli._common import fail
from agentguard.config import StorageConfig
from agentguard.evaluation import CaseReference, Evaluation, EvaluationStore, SQLiteEvaluationStore
from agentguard.storage import (
    QueryableStorage,
    RunQuery,
    StorageBackend,
    StorageError,
    StorageNotFoundError,
    read_only_url,
)

LATEST = "latest"
SHORT_ID = 8  # Characters of an ID in a table.
RUN_HELP = "Run ID, its first characters (at least 4), or latest."
EVALUATION_HELP = "Evaluation ID, its first characters (at least 4), baseline name, or latest."
_PREFIX = re.compile(r"[0-9a-f][0-9a-f-]{3,34}")
_PAGE = 200


def find_run_id(storage: StorageBackend, text: str) -> UUID:
    """Return the ID of a stored run, or end the command."""
    try:
        return storage.get_run(UUID(text)).id
    except StorageNotFoundError:
        fail(f"run not found: {text}", code=2)
    except ValueError:
        pass
    if text == LATEST and isinstance(storage, QueryableStorage):
        runs = storage.query_runs(RunQuery(limit=1)).runs
        return runs[0].id if runs else fail("there is no run yet", code=2)
    prefix = text.lower()
    if not _PREFIX.fullmatch(prefix):
        fail(f"invalid run ID: {text}", code=2)
    found = _only_match(prefix, storage.list_run_ids(), "runs")
    return found or fail(f"run not found: {text}", code=2)


def find_evaluation(store: EvaluationStore, text: str) -> Evaluation:
    """Return an evaluation, or end the command.

    The name of a baseline takes precedence over the beginning of an ID, but not
    over ``latest``: a comparison with an old evaluation could hide a regression.
    """
    if text == LATEST:
        evaluations = store.list(limit=1)
        return evaluations[0] if evaluations else fail("there is no evaluation yet", code=2)
    try:
        return store.resolve(text)
    except StorageNotFoundError:
        prefix = text.lower()
        if _PREFIX.fullmatch(prefix):
            found = _only_match(prefix, _evaluation_ids(store), "evaluations")
            if found is not None:
                return store.get(found)
        fail(f"there is no evaluation or baseline {text!r}", code=2)


def find_evaluations_of_run(database_url: str | None, run_id: UUID) -> tuple[CaseReference, ...]:
    """Return where a run was evaluated, without adding tables to a database that has none."""
    config = StorageConfig(database_url) if database_url is not None else StorageConfig()
    try:
        with SQLiteEvaluationStore(read_only_url(str(config.database_url))) as store:
            return store.find_run(run_id)
    except (StorageError, ValueError):
        return ()


def _evaluation_ids(store: EvaluationStore) -> Iterator[UUID]:
    offset = 0
    while page := store.list(limit=_PAGE, offset=offset):
        yield from (item.info.id for item in page)
        offset += _PAGE


def _only_match(prefix: str, ids: Iterable[UUID], what: str) -> UUID | None:
    matches = [item for item in ids if str(item).startswith(prefix)]
    if len(matches) > 1:
        shown = ", ".join(map(str, matches[:5])) + (", ..." if len(matches) > 5 else "")
        fail(f"{len(matches)} {what} start with {prefix}: {shown}", code=2)
    return matches[0] if matches else None
