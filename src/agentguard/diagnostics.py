"""Checks of an installation. They read only, and never report secrets or run content."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import agentguard
from agentguard.config import DATABASE_URL_ENV, StorageConfig
from agentguard.evaluation.judge import DISABLE_VARIABLE, model_calls_disabled
from agentguard.integrations import AdapterError
from agentguard.integrations.langchain import compat as langchain
from agentguard.integrations.langgraph import LangGraphAdapter
from agentguard.integrations.openai_agents import compat as openai_agents
from agentguard.storage import database_file
from agentguard.storage.locations import TABLES, stored_tables

MINIMUM_PYTHON = (3, 11)
CORE_PACKAGES = ("pydantic", "rich", "sqlalchemy", "typer")


class CheckStatus(StrEnum):
    OK = "ok"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Check:
    """The result of one check, and what to do about it."""

    id: str
    status: CheckStatus
    message: str
    fix: str | None = None


@dataclass(frozen=True, slots=True)
class _Integration:
    id: str
    distribution: str
    extra: str
    supported: str

    def is_supported(self, version: str) -> bool:
        if self.id == "langchain":
            return langchain.is_supported_version(version)
        if self.id == "openai-agents":
            return openai_agents.is_supported_version(version)
        return version == LangGraphAdapter.supported_langgraph_version

    def load(self) -> None:
        if self.id == "langchain":
            langchain.check_optional_dependency()
        elif self.id == "openai-agents":
            openai_agents.check_optional_dependency()
        else:
            LangGraphAdapter.check_optional_dependency()


INTEGRATIONS = (
    _Integration("langchain", langchain.DISTRIBUTION, "langchain", langchain.SUPPORTED_VERSIONS),
    _Integration(
        "langgraph", "langgraph", "langgraph", f"=={LangGraphAdapter.supported_langgraph_version}"
    ),
    _Integration(
        "openai-agents",
        openai_agents.DISTRIBUTION,
        "openai-agents",
        openai_agents.SUPPORTED_VERSIONS,
    ),
)


def run_checks(
    database: str | None = None, *, load_integrations: bool = False
) -> tuple[Check, ...]:
    """Check Python, the packages, the integrations, and the configured database.

    ``load_integrations`` also imports the installed frameworks, which can take
    seconds.
    """
    return (
        _check_python(),
        Check(
            "agentguard",
            CheckStatus.OK,
            f"{agentguard.__version__} in {Path(agentguard.__file__).parent}",
        ),
        *(_check_package(name) for name in CORE_PACKAGES),
        *(_check_integration(item, load_integrations) for item in INTEGRATIONS),
        _check_model_calls(),
        *_check_database(database),
    )


def _check_python() -> Check:
    found = f"{platform.python_version()} at {sys.executable}"
    if sys.version_info[:2] >= MINIMUM_PYTHON:
        return Check("python", CheckStatus.OK, found)
    needed = ".".join(map(str, MINIMUM_PYTHON))
    return Check("python", CheckStatus.ERROR, found, f"use Python {needed} or later")


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_package(name: str) -> Check:
    if version := _version(name):
        return Check(name, CheckStatus.OK, version)
    return Check(name, CheckStatus.ERROR, "not installed", "reinstall agentguard")


def _check_integration(item: _Integration, load: bool) -> Check:
    check_id = f"integration:{item.id}"
    install = f"install agentguard[{item.extra}]"
    version = _version(item.distribution)
    if version is None:
        return Check(check_id, CheckStatus.INFO, "not installed (optional)", install)
    if not item.is_supported(version):
        return Check(
            check_id,
            CheckStatus.WARNING,
            f"{version} is not supported; supported is {item.supported}",
            f"install {item.distribution}{item.supported}",
        )
    if load:
        try:
            item.load()
        except AdapterError as exc:
            return Check(check_id, CheckStatus.ERROR, str(exc), f"re{install}")
        except Exception as exc:  # A broken framework can raise anything on import.
            message = f"{version} cannot be imported ({type(exc).__name__})"
            return Check(check_id, CheckStatus.ERROR, message, f"re{install}")
    return Check(check_id, CheckStatus.OK, version)


def _check_model_calls() -> Check:
    message = "allowed only with --allow-model-calls"
    if model_calls_disabled():
        message = f"disabled (from {DISABLE_VARIABLE})"
    return Check("model-calls", CheckStatus.INFO, message)


def database_source(database: str | None) -> str:
    """Return what decides which database is used, if the command line gives ``database``."""
    if database is not None:
        return "--database-url"
    return DATABASE_URL_ENV if os.environ.get(DATABASE_URL_ENV) else "default"


def database_path(database: str | None) -> Path | None:
    """Return the configured file, or ``None`` if the database is not a file."""
    try:
        config = StorageConfig(database) if database is not None else StorageConfig()
        return database_file(str(config.database_url))
    except ValueError:
        return None


def _check_database(database: str | None) -> Iterator[Check]:
    source = database_source(database)
    configure = f"set --database-url or {DATABASE_URL_ENV} to a file"
    try:
        config = StorageConfig(database) if database is not None else StorageConfig()
    except ValueError as exc:
        # The value itself could be the URL of a server with a password.
        yield Check("database", CheckStatus.ERROR, f"{exc} (from {source})", configure)
        return
    try:
        path = database_file(str(config.database_url))
    except ValueError:
        message = f"not a file, so nothing is kept (from {source})"
        yield Check("database", CheckStatus.WARNING, message, configure)
        return
    where = f"{path} (from {source})"
    if path.is_dir():
        yield Check("database", CheckStatus.ERROR, f"{where} is a directory", configure)
    elif path.exists():
        yield from _check_file(path, where)
    else:
        parent = next(item for item in path.parents if item.exists() or item == item.parent)
        if parent.is_dir():
            message = f"{where} does not exist yet; recording a run creates it"
            yield Check("database", CheckStatus.INFO, message)
        else:
            message = f"{where} cannot be created, because {parent} is not a directory"
            yield Check("database", CheckStatus.ERROR, message, configure)


def _check_file(path: Path, where: str) -> Iterator[Check]:
    try:
        # sqlite3 rather than a backend, which would create missing tables.
        tables = stored_tables(path)
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
            counts = {
                name: connection.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                for name in ("runs", "evaluations")
                if name in tables
            }
    except sqlite3.Error as exc:
        fix = "choose another file, or check its permissions"
        if "locked" in str(exc):
            fix = "close the program that uses it, or try again later"
        yield Check("database", CheckStatus.ERROR, f"{where} cannot be read: {exc}", fix)
        return
    if tables and not tables & TABLES:
        fix = "choose another file; AgentGuard would add its tables to this one"
        message = f"{where} belongs to another program"
        yield Check("database", CheckStatus.WARNING, message, fix)
        return
    try:
        with path.open("r+b"):  # Opening changes nothing.
            pass
    except OSError:
        fix = "check the permissions of the file"
        yield Check("database", CheckStatus.WARNING, f"{where} cannot be written", fix)
    else:
        yield Check("database", CheckStatus.OK, where)
    runs, evaluations = counts.get("runs", 0), counts.get("evaluations", 0)
    yield Check("contents", CheckStatus.INFO, f"runs: {runs}, evaluations: {evaluations}")


__all__ = ["Check", "CheckStatus", "database_path", "database_source", "run_checks"]
