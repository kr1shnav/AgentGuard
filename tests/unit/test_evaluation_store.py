"""Storage of evaluations and baselines."""

import asyncio
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import pytest

from agentguard.config import StorageConfig
from agentguard.core.models import AgentRun
from agentguard.evaluation.results import (
    DatasetInfo,
    EvaluatedCase,
    Evaluation,
    EvaluationInfo,
    Score,
    SummaryBuilder,
)
from agentguard.evaluation.store import (
    EvaluationStore,
    SQLiteEvaluationStore,
    create_evaluation_store,
)
from agentguard.storage.async_sqlite import AsyncSQLiteStorageBackend
from agentguard.storage.exceptions import (
    StorageError,
    StorageNotFoundError,
    TransientStorageError,
)
from agentguard.storage.sqlite import SQLiteStorageBackend
from agentguard.testing import CaseResult, CaseStatus, CheckResult, Figures

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def new(cases=2, name="e", started_at=NOW):
    dataset = DatasetInfo(name="d", fingerprint="f", cases=cases)
    return Evaluation(info=EvaluationInfo(name=name, dataset=dataset, started_at=started_at))


def case(name, status="passed", *scores, actual=None, **figures):
    check = CheckResult(check="c", status="passed", message="", actual=actual)
    result = CaseResult(
        case_id=name,
        case_fingerprint=name,
        status=status,
        run_id=uuid4(),
        checks=(check,),
        figures=Figures(**figures),
    )
    return EvaluatedCase(result=result, scores=scores)


def finished(evaluation, *cases):
    builder = SummaryBuilder()
    for item in cases:
        builder.add(item)
    return evaluation.model_copy(
        update={"summary": builder.build(), "finished_at": NOW + timedelta(seconds=1)}
    )


def save(store, *cases, **options):
    cases = cases or (case("a"), case("b"))
    evaluation = new(len(cases), **options)
    store.start(evaluation)
    store.add_cases(evaluation.info.id, cases)
    result = finished(evaluation, *cases)
    store.finish(result)
    return result


@pytest.fixture
def path(tmp_path):
    return tmp_path / "db.sqlite"


@pytest.fixture(params=["memory", "file"])
def store(request, path):
    with SQLiteEvaluationStore(":memory:" if request.param == "memory" else path) as store:
        yield store


def test_lifecycle_and_round_trip(store) -> None:
    assert isinstance(store, EvaluationStore)
    evaluation = new(3)
    evaluation_id = evaluation.info.id
    store.start(evaluation)
    assert store.get(evaluation_id) == evaluation
    assert not store.get(evaluation_id).is_complete
    score = Score(evaluator="e", criterion="c", value=0.1, threshold=0.5, details={"x": ["é"]})
    cases = (
        case("b", "passed", score, estimated_cost=Decimal("0.10"), currency="USD"),
        case("a", "error", tool_calls=("t", None)),
        case("c", actual="\ud800"),
    )
    store.add_cases(evaluation_id, cases[:2])
    store.add_cases(evaluation_id, ())
    store.add_cases(evaluation_id, cases[2:])
    assert tuple(store.iter_cases(evaluation_id)) == cases
    # The status with the score counts, not that of the checks alone.
    assert [c.result.case_id for c in store.iter_cases(evaluation_id, [CaseStatus.FAILED])] == ["b"]
    assert list(store.iter_cases(evaluation_id, ())) == []
    result = finished(evaluation, *cases)
    store.finish(result)
    assert store.get(evaluation_id) == store.resolve(str(evaluation_id)) == result
    assert result.is_complete


def test_refused_changes_have_no_effect(store) -> None:
    evaluation = new()
    evaluation_id = evaluation.info.id
    store.start(evaluation)
    with pytest.raises(StorageError, match="already stored"):
        store.start(evaluation)
    store.add_cases(evaluation_id, [case("a")])
    for batch in ([case("b"), case("a")], [case("b"), case("b")]):
        with pytest.raises(StorageError, match="already is a result of case"):
            store.add_cases(evaluation_id, batch)
    assert [c.result.case_id for c in store.iter_cases(evaluation_id)] == ["a"]
    with pytest.raises(ValueError, match="finished_at"):
        store.finish(evaluation)
    with pytest.raises(StorageError, match="covers 2 cases, but 1 are stored"):
        store.finish(finished(evaluation, case("a"), case("b")))
    result = finished(evaluation, case("a"))
    store.finish(result)
    for change in (
        lambda: store.finish(result),
        lambda: store.add_cases(evaluation_id, [case("b")]),
    ):
        with pytest.raises(StorageError, match="already finished"):
            change()
    with pytest.raises(ValueError, match="finished already"):
        store.start(finished(new()))
    assert store.get(evaluation_id) == result


def test_unknown_evaluation(store) -> None:
    unknown = uuid4()
    for call in (
        lambda: store.get(unknown),
        lambda: store.iter_cases(unknown),
        lambda: store.add_cases(unknown, [case("a")]),
        lambda: store.finish(finished(new())),
        lambda: store.delete(unknown),
        lambda: store.set_baseline("x", unknown),
        lambda: store.get_baseline("x"),
        lambda: store.delete_baseline("x"),
        lambda: store.resolve("x"),
        lambda: store.resolve(str(unknown)),
    ):
        with pytest.raises(StorageNotFoundError):
            call()


def test_list_is_sorted_by_time_and_not_by_text(store) -> None:
    zone = timezone(timedelta(hours=5))
    middle = save(store, started_at=(NOW + timedelta(microseconds=1)).astimezone(zone))
    oldest = save(store, name="other")
    latest = save(store, started_at=NOW + timedelta(seconds=1))
    assert store.list() == (latest, middle, oldest)
    assert store.list(limit=1, offset=1) == (middle,)
    assert store.list(name="other") == (oldest,)
    for options in ({"limit": 0}, {"offset": -1}, {"limit": 2**63}):
        with pytest.raises(ValueError):
            store.list(**options)


def test_baselines(store) -> None:
    first, second = save(store), save(store)
    store.set_baseline("main", first.info.id)
    store.set_baseline("a b", first.info.id)
    assert store.get_baseline("main") == store.resolve("main") == first
    with pytest.raises(StorageError, match="is the baseline 'a b'"):
        store.delete(first.info.id)
    store.set_baseline("main", second.info.id)
    assert store.list_baselines() == {"a b": first.info.id, "main": second.info.id}
    store.delete_baseline("a b")
    store.delete(first.info.id)
    assert store.list() == (second,)
    with pytest.raises(StorageNotFoundError):
        store.iter_cases(first.info.id)


def test_incomplete_evaluation_cannot_be_a_baseline(store) -> None:
    good = save(store)
    store.set_baseline("main", good.info.id)
    running = new(2)
    store.start(running)
    partial = new(2)
    store.start(partial)
    store.add_cases(partial.info.id, [case("a")])
    store.finish(finished(partial, case("a")))
    for evaluation in (running, partial):
        with pytest.raises(StorageError, match="not complete"):
            store.set_baseline("main", evaluation.info.id)
    assert store.get_baseline("main") == good


@pytest.mark.parametrize("name", ["", " a", "a\n", "x" * 201, str(uuid4()), uuid4().hex, "\ud800"])
def test_invalid_baseline_names(name) -> None:
    with SQLiteEvaluationStore() as store:
        with pytest.raises(ValueError, match="baseline name"):
            store.set_baseline(name, uuid4())


def test_iteration_in_batches_does_not_block_writers(path) -> None:
    cases = [case(str(number)) for number in range(250)]
    with SQLiteEvaluationStore(path) as store, SQLiteEvaluationStore(path) as other:
        evaluation = save(store, *cases)
        iterator = store.iter_cases(evaluation.info.id)
        assert next(iterator) == cases[0]
        save(other)
        assert list(iterator) == cases[1:]
        iterator = store.iter_cases(evaluation.info.id)
        next(iterator)
        other.delete(evaluation.info.id)
        with pytest.raises(StorageNotFoundError):
            list(iterator)


def test_unreadable_documents(path) -> None:
    with SQLiteEvaluationStore(path) as store:
        evaluation = save(store)
        with sqlite3.connect(path) as connection:
            connection.execute("UPDATE evaluation_cases SET result = '{' WHERE position = 1")
        connection.close()
        cases = store.iter_cases(evaluation.info.id)
        next(cases)
        with pytest.raises(StorageError, match="failed to read cases"):
            next(cases)
        for document in ("{", "{}", "[" * 100_000):
            with sqlite3.connect(path) as connection:
                connection.execute("UPDATE evaluations SET info = ?", (document,))
            connection.close()
            for read in (lambda: store.get(evaluation.info.id), store.list):
                with pytest.raises(StorageError, match="not readable"):
                    read()
        store.delete(evaluation.info.id)


def test_locked_database_is_transient(path) -> None:
    with SQLiteEvaluationStore(f"sqlite:///{path}?timeout=0") as store:
        evaluation = new()
        store.start(evaluation)
        blocker = sqlite3.connect(path, isolation_level=None)
        blocker.execute("BEGIN IMMEDIATE")
        try:
            with pytest.raises(TransientStorageError):
                store.add_cases(evaluation.info.id, [case("a")])
            # Existing tables can be opened and read meanwhile.
            with SQLiteEvaluationStore(path) as other:
                assert other.get(evaluation.info.id) == evaluation
        finally:
            blocker.close()
        store.add_cases(evaluation.info.id, [case("a")])
        assert len(list(store.iter_cases(evaluation.info.id))) == 1


def test_not_a_database(tmp_path) -> None:
    (tmp_path / "x").write_bytes(b"no database" * 100)
    with pytest.raises(StorageError, match="failed to open"):
        SQLiteEvaluationStore(tmp_path / "x")


def test_next_to_open_trace_backends(path) -> None:
    def schema():
        connection = sqlite3.connect(path)
        rows = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE tbl_name IN ('runs', 'events') ORDER BY name"
        ).fetchall()
        connection.close()
        return rows

    async def check():
        async with AsyncSQLiteStorageBackend(path) as traces:
            before = schema()
            with SQLiteEvaluationStore(path) as store:
                evaluation = new(20)
                store.start(evaluation)
                for number in range(20):
                    await asyncio.gather(
                        traces.save_run(AgentRun(agent_name="x")),
                        asyncio.to_thread(store.add_cases, evaluation.info.id, [case(str(number))]),
                    )
                assert len(list(store.iter_cases(evaluation.info.id))) == 20
            assert len(await traces.list_run_ids()) == 20
            assert schema() == before

    asyncio.run(check())
    with SQLiteStorageBackend(path) as traces, SQLiteEvaluationStore(path) as store:
        traces.clear()
        assert len(store.list()) == 1


def test_threads_share_a_store(store) -> None:
    evaluation = new(80)
    store.start(evaluation)

    def add(worker):
        for number in range(10):
            store.add_cases(evaluation.info.id, [case(f"{worker}-{number}")])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(8)))
    names = [item.result.case_id for item in store.iter_cases(evaluation.info.id)]
    assert len(set(names)) == 80
    assert [name for name in names if name[0] == "3"] == [f"3-{number}" for number in range(10)]


_PROCESS = """
import sys
from uuid import UUID
from agentguard.evaluation.results import EvaluatedCase
from agentguard.evaluation.store import SQLiteEvaluationStore
from agentguard.testing import CaseResult

path, evaluation_id, worker = sys.argv[1:]
print("ready", flush=True)
sys.stdin.readline()
with SQLiteEvaluationStore(path) as store:
    if evaluation_id != "-":
        for number in range(20):
            result = CaseResult(
                case_id=f"{worker}-{number}", case_fingerprint="f", status="passed"
            )
            store.add_cases(UUID(evaluation_id), [EvaluatedCase(result=result)])
"""


def run_processes(path, evaluation_id, count):
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _PROCESS, str(path), str(evaluation_id), str(worker)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for worker in range(count)
    ]
    for process in processes:
        assert process.stdout.readline() == "ready\n"
    for process in processes:
        process.stdin.write("\n")
        process.stdin.flush()
    for process in processes:
        _, errors = process.communicate(timeout=60)
        assert process.returncode == 0, errors


def test_processes_create_and_write_at_the_same_time(path) -> None:
    run_processes(path, "-", 3)
    evaluation = new(40)
    with SQLiteEvaluationStore(path) as store:
        store.start(evaluation)
        run_processes(path, evaluation.info.id, 2)
        assert len({c.result.case_id for c in store.iter_cases(evaluation.info.id)}) == 40


def test_configured_store_uses_the_database_of_the_traces(tmp_path, monkeypatch) -> None:
    path = tmp_path / "new" / "db.sqlite"
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", str(path))
    with create_evaluation_store() as store:
        evaluation = save(store)
    with create_evaluation_store(StorageConfig(path)) as store:
        assert store.list() == (evaluation,)
    with create_evaluation_store(StorageConfig.in_memory()) as store:
        save(store)
        with ThreadPoolExecutor(1) as pool:
            assert len(pool.submit(store.list).result()) == 1


def test_pages_of_cases(store) -> None:
    cases = [case(str(n), "failed" if n % 3 == 0 else "passed") for n in range(10)]
    evaluation_id = save(store, *cases).info.id
    save(store, case("other", "failed"))
    page = store.page_cases(evaluation_id, limit=4, offset=8)
    assert (page.cases, page.total) == (((8, cases[8]), (9, cases[9])), 10)
    page = store.page_cases(evaluation_id, [CaseStatus.FAILED], limit=2, offset=1)
    assert (page.cases, page.total) == (((3, cases[3]), (6, cases[6])), 4)
    assert store.page_cases(evaluation_id, (), offset=99).total == 0
    assert store.get_case(evaluation_id, 3) == cases[3]
    for unknown in (lambda: store.get_case(evaluation_id, 10), lambda: store.page_cases(uuid4())):
        with pytest.raises(StorageNotFoundError):
            unknown()
    with pytest.raises(ValueError):
        store.page_cases(evaluation_id, limit=0)


def test_find_the_evaluations_of_a_run(store) -> None:
    first, other = case("a"), case("b")
    # The ID in another field is not a result of the run.
    mention = case("c", actual=str(first.result.run_id))
    old = save(store, first, other, name="old")
    latest = save(store, mention, first, name="new", started_at=NOW + timedelta(days=1))
    found = store.find_run(first.result.run_id)
    assert [(item.evaluation_id, item.evaluation_name, item.position) for item in found] == [
        (latest.info.id, "new", 1),
        (old.info.id, "old", 0),
    ]
    assert (found[0].case_id, found[0].status) == ("a", CaseStatus.PASSED)
    assert len(store.find_run(first.result.run_id, limit=1)) == 1
    assert store.find_run(uuid4()) == ()


def test_count(store) -> None:
    assert store.count() == 0
    for name in "aab":
        save(store, name=name)
    assert (store.count(), store.count("a"), store.count("x")) == (3, 2, 0)
