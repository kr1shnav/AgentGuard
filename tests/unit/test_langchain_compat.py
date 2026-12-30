import importlib
import importlib.metadata
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from agentguard.integrations.exceptions import (
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
)
from agentguard.integrations.langchain import SUPPORTED_VERSIONS, check_optional_dependency
from agentguard.integrations.langchain.compat import is_supported_version

PROJECT = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]


@pytest.mark.parametrize("version", ["1.7.5", "1.8", "1.9.5", "1.9.8", "1.10.0", "1.9.5.post1"])
def test_supported_versions(version: str) -> None:
    assert is_supported_version(version)


@pytest.mark.parametrize("version", ["0.3.86", "1.0.0", "1.7.4", "2.0.0", "2.0.0a1", "unknown", ""])
def test_unsupported_versions(version: str) -> None:
    assert not is_supported_version(version)


def test_extra_matches_runtime_range_and_core_does_not_require_langchain() -> None:
    assert PROJECT["optional-dependencies"]["langchain"] == [f"langchain-core{SUPPORTED_VERSIONS}"]
    assert not any("langchain" in item for item in PROJECT["dependencies"])


def test_check_reports_missing_package_with_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(MissingOptionalDependencyError, match=r"agentguard\[langchain\]") as error:
        check_optional_dependency()
    assert isinstance(error.value.__cause__, ImportError)


def test_check_rejects_unsupported_version(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_core")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.4.9")
    with pytest.raises(UnsupportedFrameworkVersionError, match="1.4.9"):
        check_optional_dependency()


def test_check_returns_installed_version() -> None:
    pytest.importorskip("langchain_core")
    assert check_optional_dependency() == importlib.metadata.version("langchain-core")


def test_packages_import_when_langchain_is_unavailable() -> None:
    script = """
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"langchain", "langchain_core"}:
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, Block())
import agentguard
import agentguard.cli
import agentguard.integrations.langchain as integration
from agentguard.integrations import MissingOptionalDependencyError

try:
    integration.check_optional_dependency()
except MissingOptionalDependencyError:
    print("isolated")
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "isolated"
