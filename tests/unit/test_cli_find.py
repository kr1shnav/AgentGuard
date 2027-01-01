"""Naming runs and evaluations by short IDs, and linking them."""

import json
import sqlite3
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from typer.testing import CliRunner

from agentguard.cli import app
from agentguard.evaluation import SQLiteEvaluationStore
from agentguard.storage import SQLiteStorageBackend
from tests.unit.test_evaluation_store import NOW, case, save
from tests.unit.test_run_queries import START, add_run

FIRST = UUID("abcd1234-0000-4000-8000-000000000001")
SECOND = UUID("abcd5678-0000-4000-8000-000000000002")


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "db.sqlite"
    with SQLiteStorageBackend(path) as storage:
        add_run(storage, id=FIRST, agent_name="first", started_at=START + timedelta(days=1))
        add_run(storage, id=SECOND, agent_name="second")
    return path


def invoke(database, *arguments, code=0):
    result = CliRunner().invoke(app, ["--database-url", str(database), *arguments])
    assert result.exit_code == code, result.output
    return result


def shown(database, text):
    return json.loads(invoke(database, "show-run", text, "--json").stdout)["agent_name"]


def test_short_run_ids(database) -> None:
    for text in ("abcd1", "ABCD1234-0000", "abcd12340000400080000000000000 01".replace(" ", "")):
        assert shown(database, text) == "first"
    assert shown(database, "latest") == "first"
    for command in ("show-run", "show-trace", "inspect-run", "metrics", "export"):
        assert str(SECOND) in invoke(database, command, "abcd5").output
        ambiguous = invoke(database, command, "abcd", code=2).stderr
        assert "2 runs start with abcd" in ambiguous and str(FIRST) in ambiguous
        assert "run not found" in invoke(database, command, "ffff", code=2).stderr
        assert "run not found" in invoke(database, command, str(uuid4()), code=2).stderr
        for invalid in ("abc", "x", "abcdx", "", "%"):
            assert "invalid run ID" in invoke(database, command, invalid, code=2).stderr


def test_latest_without_any_run(tmp_path) -> None:
    SQLiteStorageBackend(tmp_path / "x.sqlite").close()
    assert "no run yet" in invoke(tmp_path / "x.sqlite", "show-run", "latest", code=2).stderr


def test_short_evaluation_ids(database) -> None:
    with SQLiteEvaluationStore(database) as store:
        old = save(store, name="old").info.id
        new = save(store, name="new", started_at=NOW + timedelta(days=1)).info.id

        def name(text):
            document = json.loads(invoke(database, "show-evaluation", text, "--json").stdout)
            return document["info"]["name"]

        assert name(str(old)[:12]) == "old"
        assert name("latest") == "new"
        # A baseline keeps its name, even if it looks like the start of an ID.
        store.set_baseline(str(new)[:8], old)
        assert name(str(new)[:8]) == "old"
        # But latest does not change its meaning, which could hide a regression.
        store.set_baseline("latest", old)
        assert name("latest") == "new"
    assert "choose another" in invoke(database, "set-baseline", "latest", str(old), code=2).stderr
    for text in ("ffffffff", "nothing"):
        assert (
            "no evaluation or baseline" in invoke(database, "show-evaluation", text, code=2).stderr
        )
    invoke(database, "compare", str(old)[:12], str(new)[:12])


def test_latest_without_any_evaluation(tmp_path) -> None:
    SQLiteEvaluationStore(tmp_path / "x.sqlite").close()
    result = invoke(tmp_path / "x.sqlite", "show-evaluation", "latest", code=2)
    assert "no evaluation yet" in result.stderr


def test_show_run_names_its_evaluations(database) -> None:
    tables = "SELECT count(*) FROM sqlite_master WHERE name = 'evaluations'"
    assert json.loads(invoke(database, "show-run", "abcd1", "--json").stdout)["evaluations"] == []
    connection = sqlite3.connect(database)
    assert connection.execute(tables).fetchone() == (0,)
    connection.close()

    item = case("refund", "failed")
    item = item.model_copy(update={"result": item.result.model_copy(update={"run_id": FIRST})})
    with SQLiteEvaluationStore(database) as store:
        evaluation_id = save(store, item, name="orders").info.id
    text = invoke(database, "show-run", "abcd1").stdout
    assert f"Evaluated in orders ({evaluation_id}), case refund: failed" in text
    document = json.loads(invoke(database, "show-run", "abcd1", "--json").stdout)
    assert document["id"] == str(FIRST)
    assert document["evaluations"][0]["case_id"] == "refund"
