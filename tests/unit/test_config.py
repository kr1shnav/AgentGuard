from pathlib import Path

import pytest

from agentguard.config import DATABASE_URL_ENV, IN_MEMORY_DATABASE_URL, StorageConfig
from agentguard.core import AgentRun
from agentguard.storage import StorageNotFoundError, create_storage_backend


def test_default_configuration_uses_agentguard_home_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DATABASE_URL_ENV, raising=False)

    config = StorageConfig()

    assert config.database_url == str(Path.home() / ".agentguard" / "agentguard.sqlite")


def test_explicit_path_overrides_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(DATABASE_URL_ENV, str(tmp_path / "environment.sqlite"))
    explicit = tmp_path / "explicit.sqlite"

    config = StorageConfig(explicit)

    assert config.database_url == str(explicit)


def test_environment_url_is_loaded_when_no_explicit_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DATABASE_URL_ENV, IN_MEMORY_DATABASE_URL)

    assert StorageConfig().database_url == IN_MEMORY_DATABASE_URL


def test_in_memory_configuration_is_explicit() -> None:
    assert StorageConfig.in_memory().database_url == IN_MEMORY_DATABASE_URL


@pytest.mark.parametrize(
    "value",
    ["", "   ", "postgresql://localhost/agentguard", "mysql://localhost/agentguard", "sqlite:///"],
)
def test_invalid_database_urls_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        StorageConfig(value)


def test_factory_creates_working_backend_from_path(tmp_path: Path) -> None:
    database = tmp_path / "nested" / "agentguard.sqlite"
    backend = create_storage_backend(StorageConfig(database))
    run = AgentRun(agent_name="factory")

    backend.save_run(run)

    assert backend.get_run(run.id).id == run.id
    backend.close()
    assert database.exists()


def test_factory_creates_isolated_in_memory_backend() -> None:
    first = create_storage_backend(StorageConfig.in_memory())
    second = create_storage_backend(StorageConfig.in_memory())
    first_run = AgentRun(agent_name="first")
    second_run = AgentRun(agent_name="second")

    first.save_run(first_run)
    second.save_run(second_run)

    assert first.get_run(first_run.id).id == first_run.id
    with pytest.raises(StorageNotFoundError):
        first.get_run(second_run.id)
    first.close()
    second.close()
