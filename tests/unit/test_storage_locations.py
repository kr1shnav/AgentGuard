"""Files with unusual names, and opening them without write access."""

import hashlib
import sqlite3
import sys
from pathlib import Path

import pytest

from agentguard.config import StorageConfig
from agentguard.core.models import AgentRun
from agentguard.evaluation.store import SQLiteEvaluationStore
from agentguard.storage import (
    SQLiteStorageBackend,
    StorageError,
    create_storage_backend,
    database_file,
    read_only_url,
)

NAMES = ["plain", "with space", "h#sh", "%41 100%", "é&=+", "a'b"]
if sys.platform != "win32":
    NAMES.append("what?mode=rw")


@pytest.fixture(params=NAMES)
def database(request, tmp_path) -> Path:
    path = tmp_path / request.param / f"{request.param}.sqlite"
    path.parent.mkdir()
    return path


def test_file_has_the_given_name(database) -> None:
    run = AgentRun(agent_name="a")
    with SQLiteStorageBackend(database) as storage, SQLiteEvaluationStore(database) as store:
        storage.save_run(run)
        assert store.list() == ()
    assert list(database.parent.iterdir()) == [database]
    before = hashlib.sha256(database.read_bytes()).digest()
    url = read_only_url(str(database))
    with SQLiteStorageBackend(url) as storage, SQLiteEvaluationStore(url) as store:
        assert storage.get_run(run.id) == run
        assert store.list() == ()
        for write in (lambda: storage.save_run(run), storage.clear):
            with pytest.raises(StorageError):
                write()
    assert list(database.parent.iterdir()) == [database]
    assert hashlib.sha256(database.read_bytes()).digest() == before


def test_missing_file_is_not_created(database) -> None:
    for path in (database, database.parent / "missing" / "x.sqlite"):
        with pytest.raises(StorageError):
            SQLiteStorageBackend(read_only_url(str(path)))
    assert list(database.parent.iterdir()) == []


def test_database_of_an_earlier_version_is_not_changed(tmp_path) -> None:
    path = tmp_path / "old.sqlite"
    with SQLiteStorageBackend(path) as storage:
        storage.save_run(AgentRun(agent_name="a"))
    with sqlite3.connect(path) as connection:
        connection.execute("DROP INDEX ix_runs_started_at_us")
    connection.close()
    before = path.read_bytes()
    with SQLiteStorageBackend(read_only_url(str(path))) as storage:
        assert len(storage.list_run_ids()) == 1
    with pytest.raises(StorageError):
        SQLiteEvaluationStore(read_only_url(str(path)))
    assert path.read_bytes() == before


def test_urls(tmp_path) -> None:
    path = tmp_path / "a b.sqlite"
    url = f"sqlite:///{path.as_posix()}?timeout=1"
    assert database_file(url) == database_file(str(path)) == path
    with SQLiteStorageBackend(url) as storage:
        run = AgentRun(agent_name="a")
        storage.save_run(run)
    with SQLiteStorageBackend(read_only_url(url)) as storage:
        assert storage.get_run(run.id) == run


@pytest.mark.parametrize(
    "database", [":memory:", "sqlite://", "sqlite:///:memory:", "sqlite:///file:x?uri=true"]
)
def test_only_files_can_be_read_only(database) -> None:
    for function in (database_file, read_only_url):
        with pytest.raises(ValueError, match="must be a file"):
            function(database)


def test_network_path_is_not_a_host() -> None:
    assert "file:////server/share/x.sqlite" in read_only_url("//server/share/x.sqlite").replace(
        "%2F", "/"
    ).replace("%3A", ":")


def test_home_directory_in_a_configured_path(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", "~/new/db.sqlite")
    create_storage_backend().close()
    assert (tmp_path / "new" / "db.sqlite").is_file()
    for database in ("~/x.sqlite", Path("~/x.sqlite")):
        assert Path(StorageConfig(database).database_url) == tmp_path / "x.sqlite"
