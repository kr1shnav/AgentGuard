import json
import re
import sqlite3
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentguard import diagnostics
from agentguard.cli import app
from agentguard.evaluation import SQLiteEvaluationStore
from agentguard.integrations import MissingOptionalDependencyError
from agentguard.storage import SQLiteStorageBackend
from tests.unit.test_run_queries import add_run


def run(*arguments, code=0):
    result = CliRunner().invoke(app, list(arguments))
    assert result.exit_code == code, result.output
    return result.stdout


def checks(database, *options, code=0):
    document = json.loads(
        run("--database-url", str(database), "doctor", "--json", *options, code=code)
    )
    assert document["ok"] is (code == 0)
    return {check["id"]: check for check in document["checks"]}


def test_missing_database_is_no_problem_and_is_not_created(tmp_path) -> None:
    found = checks(tmp_path / "new" / "db.sqlite")
    assert found["database"]["status"] == "info"
    assert "does not exist yet" in found["database"]["message"]
    assert list(tmp_path.iterdir()) == []


def test_contents_are_counted_without_adding_tables(tmp_path) -> None:
    path = tmp_path / "a b#%41.sqlite"
    with SQLiteStorageBackend(path) as storage:
        add_run(storage, agent_name="secret-agent", status="completed")
    before = path.read_bytes()
    text = run("--database-url", str(path), "doctor")
    assert f"OK   database: {path} (from --database-url)" in text
    assert "runs: 1, evaluations: 0" in text
    assert "No problems found." in text
    assert "secret-agent" not in text
    assert path.read_bytes() == before
    SQLiteEvaluationStore(path).close()
    assert checks(path)["contents"]["message"] == "runs: 1, evaluations: 0"


def test_unusable_databases(tmp_path) -> None:
    (tmp_path / "text").write_text("no database" * 200)
    for path in (tmp_path, tmp_path / "text", tmp_path / "text" / "db.sqlite"):
        found = checks(path, code=1)["database"]
        assert found["status"] == "error" and found["fix"]
        assert str(path) in found["message"]
    SQLiteEvaluationStore(tmp_path / "evaluations.sqlite").close()
    assert checks(tmp_path / "evaluations.sqlite")["database"]["status"] == "ok"
    connection = sqlite3.connect(tmp_path / "other.sqlite")
    connection.execute("CREATE TABLE notes (id)")
    connection.close()
    assert checks(tmp_path / "other.sqlite")["database"]["status"] == "warning"
    assert checks("sqlite://")["database"]["status"] == "warning"


def test_source_of_the_database(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", str(tmp_path / "env.sqlite"))
    assert "env.sqlite (from AGENTGUARD_DATABASE_URL)" in run("doctor")
    monkeypatch.delenv("AGENTGUARD_DATABASE_URL")
    monkeypatch.setattr("agentguard.config._default_database_path", lambda: tmp_path / "d.sqlite")
    assert "d.sqlite (from default)" in run("doctor")


def test_no_secrets_are_shown(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", "postgres://user:secret@host/db")
    text = run("doctor", code=1)
    assert "only sqlite database URLs are supported" in text
    assert "secret" not in text and "OPENAI" not in text and "user:" not in text


def test_integrations(monkeypatch, tmp_path) -> None:
    versions = {"langchain-core": "0.1.0", "langgraph": "0.6.11"}
    found = diagnostics._version
    monkeypatch.setattr(
        diagnostics,
        "_version",
        lambda name: found(name) if name in diagnostics.CORE_PACKAGES else versions.get(name),
    )
    path = tmp_path / "db.sqlite"
    result = checks(path)
    assert result["integration:openai-agents"]["status"] == "info"
    assert result["integration:openai-agents"]["fix"] == "install agentguard[openai-agents]"
    assert result["integration:langchain"]["status"] == "warning"
    assert "0.1.0 is not supported" in result["integration:langchain"]["message"]
    assert result["integration:langgraph"]["status"] == "ok"

    def missing(error):
        def load(self):
            raise error

        monkeypatch.setattr(diagnostics._Integration, "load", load)

    for error in (MissingOptionalDependencyError("broken"), RuntimeError("secret")):
        missing(error)
        broken = checks(path, "--imports", code=1)["integration:langgraph"]
        assert broken["status"] == "error" and "secret" not in broken["message"]


def test_old_python_and_missing_package(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(diagnostics, "MINIMUM_PYTHON", (9, 0))
    monkeypatch.setattr(diagnostics, "_version", lambda name: None)
    found = checks(tmp_path / "db.sqlite", code=1)
    assert found["python"]["fix"] == "use Python 9.0 or later"
    assert found["typer"]["status"] == "error"


@pytest.mark.parametrize("option", [(), ("--imports",)])
def test_this_installation_is_healthy(tmp_path, option) -> None:
    assert checks(tmp_path / "db.sqlite", *option)["python"]["status"] == "ok"


def test_expectations_match_the_project_file() -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = {re.match(r"[\w-]+", item)[0] for item in project["dependencies"]}
    assert names == set(diagnostics.CORE_PACKAGES)
    assert project["requires-python"] == ">=" + ".".join(map(str, diagnostics.MINIMUM_PYTHON))
    assert {item.extra for item in diagnostics.INTEGRATIONS} <= set(
        project["optional-dependencies"]
    )


def test_shows_whether_model_calls_are_disabled(tmp_path, monkeypatch) -> None:
    variable = "AGENTGUARD_DISABLE_MODEL_CALLS"
    monkeypatch.delenv(variable, raising=False)
    path = tmp_path / "db.sqlite"
    assert checks(path)["model-calls"]["message"] == "allowed only with --allow-model-calls"
    monkeypatch.setenv(variable, "private")
    assert checks(path)["model-calls"]["message"] == f"disabled (from {variable})"


def test_json_names_the_database_and_its_source(tmp_path, monkeypatch) -> None:
    def database(*options, code=0):
        return json.loads(run(*options, "doctor", "--json", code=code))["database"]

    option, variable = tmp_path / "option.sqlite", tmp_path / "variable.sqlite"
    monkeypatch.setenv("AGENTGUARD_DATABASE_URL", str(variable))
    assert database() == {"path": str(variable), "source": "AGENTGUARD_DATABASE_URL"}
    given = ("--database-url", str(option))
    assert database(*given) == {"path": str(option), "source": "--database-url"}
    # Such a URL can have a password.
    unusable = {"path": None, "source": "--database-url"}
    assert database("--database-url", "postgresql://me:secret@host/db", code=1) == unusable
    monkeypatch.delenv("AGENTGUARD_DATABASE_URL")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default = tmp_path / ".agentguard" / "agentguard.sqlite"
    assert database() == {"path": str(default), "source": "default"}
