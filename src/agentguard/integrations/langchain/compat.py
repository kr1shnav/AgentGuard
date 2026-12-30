"""Optional dependency and version checks for the LangChain integration."""

from __future__ import annotations

import importlib
import importlib.metadata
import re

from agentguard.integrations.exceptions import (
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
)

DISTRIBUTION = "langchain-core"
MINIMUM_VERSION = (1, 7, 5)
MAXIMUM_VERSION_EXCLUSIVE = (2, 0, 0)
SUPPORTED_VERSIONS = ">=1.7.5,<2.0"


def installed_version() -> str | None:
    """Return the installed ``langchain-core`` version, or ``None``."""
    try:
        return importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_optional_dependency() -> str:
    """Validate the optional dependency and return its installed version."""
    try:
        importlib.import_module("langchain_core.callbacks")
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "LangChain is not installed or cannot be imported; install agentguard[langchain]"
        ) from exc
    version = installed_version()
    if version is None:
        raise MissingOptionalDependencyError(
            "langchain-core metadata is unavailable; reinstall agentguard[langchain]"
        )
    if not is_supported_version(version):
        raise UnsupportedFrameworkVersionError(
            f"unsupported langchain-core version {version!r}; "
            f"supported versions are {SUPPORTED_VERSIONS}"
        )
    return version


def is_supported_version(version: str) -> bool:
    """Return whether the release number of ``version`` is in the supported range."""
    match = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", version)
    if match is None:
        return False
    release = tuple(int(part or 0) for part in match.groups())
    return MINIMUM_VERSION <= release < MAXIMUM_VERSION_EXCLUSIVE
