import importlib
import importlib.metadata
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from agentguard.integrations import (
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
)
from agentguard.integrations.openai_agents import SUPPORTED_VERSIONS, check_optional_dependency
from agentguard.integrations.openai_agents.compat import is_supported_version

PROJECT = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]


def pretend_installed(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)


@pytest.mark.parametrize("version", ["0.28.0", "0.29.0", "0.30.0", "0.30.7", "0.30.0.post1"])
def test_supported_versions(version: str) -> None:
    assert is_supported_version(version)


@pytest.mark.parametrize("version", ["0.27.9", "0.3.0", "0.31.0", "0.31.0a1", "1.0.0", "x", ""])
def test_unsupported_versions(version: str) -> None:
    assert not is_supported_version(version)


def test_extra_matches_runtime_range_and_core_does_not_require_the_sdk() -> None:
    extras = PROJECT["optional-dependencies"]
    assert extras["openai-agents"] == [f"openai-agents{SUPPORTED_VERSIONS}"]
    assert not any("openai" in item for item in PROJECT["dependencies"])


def test_missing_package_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(MissingOptionalDependencyError, match=r"agentguard\[openai-agents\]"):
        check_optional_dependency()


def test_unsupported_version_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    pretend_installed(monkeypatch, "0.17.0")
    with pytest.raises(UnsupportedFrameworkVersionError, match="0.17.0"):
        check_optional_dependency()


def test_failing_import_is_reported_with_its_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(name: str) -> None:
        raise ImportError(name)

    pretend_installed(monkeypatch, "0.30.0")
    monkeypatch.setattr(importlib, "import_module", failing)
    with pytest.raises(MissingOptionalDependencyError, match="reinstall") as error:
        check_optional_dependency()
    assert isinstance(error.value.__cause__, ImportError)


def test_local_module_named_agents_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    pretend_installed(monkeypatch, "0.30.0")
    monkeypatch.setitem(sys.modules, "agents", ModuleType("agents"))
    with pytest.raises(MissingOptionalDependencyError, match="rename the local module"):
        check_optional_dependency()


def test_installed_sdk_is_accepted() -> None:
    pytest.importorskip("agents")
    assert check_optional_dependency() == importlib.metadata.version("openai-agents")


def test_packages_import_without_loading_the_sdk() -> None:
    script = """
import sys
sys.modules["agents"] = sys.modules["openai"] = None  # Importing either now fails.
import agentguard
import agentguard.cli
import agentguard.integrations.openai_agents
print("isolated")
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "isolated"
