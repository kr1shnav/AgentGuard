"""Optional dependency and version checks for the OpenAI Agents SDK integration."""

from __future__ import annotations

import importlib
import importlib.metadata
import re

from agentguard.integrations.exceptions import (
    MissingOptionalDependencyError,
    UnsupportedFrameworkVersionError,
)

DISTRIBUTION = "openai-agents"
MINIMUM_VERSION = (0, 28)
MAXIMUM_VERSION_EXCLUSIVE = (0, 31)
SUPPORTED_VERSIONS = ">=0.28,<0.31"


def installed_version() -> str | None:
    """Return the installed ``openai-agents`` version, or ``None``."""
    try:
        return importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_optional_dependency() -> str:
    """Validate the optional dependency and return its installed version."""
    version = installed_version()
    if version is None:
        raise MissingOptionalDependencyError(
            "the OpenAI Agents SDK is not installed; install agentguard[openai-agents]"
        )
    if not is_supported_version(version):
        raise UnsupportedFrameworkVersionError(
            f"unsupported openai-agents version {version!r}; "
            f"supported versions are {SUPPORTED_VERSIONS}"
        )
    try:
        module = importlib.import_module("agents")
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "the OpenAI Agents SDK cannot be imported; reinstall agentguard[openai-agents]"
        ) from exc
    # The import name is generic, so a local module may take its place.
    if not hasattr(module, "Runner"):
        raise MissingOptionalDependencyError(
            "the imported module 'agents' is not the OpenAI Agents SDK; "
            "rename the local module or package of that name"
        )
    return version


def is_supported_version(version: str) -> bool:
    """Return whether the release number of ``version`` is in the supported range."""
    match = re.match(r"(\d+)\.(\d+)", version)
    if match is None:
        return False
    release = (int(match[1]), int(match[2]))
    return MINIMUM_VERSION <= release < MAXIMUM_VERSION_EXCLUSIVE
