import asyncio
import importlib

import pytest

from agentguard.core import ErrorCategory
from agentguard.integrations.errors import _CATEGORIES, error_category
from agentguard.integrations.serialization import describe_error

MODULES = {
    "agents": "agents.exceptions",
    "langchain_core": "langchain_core.exceptions",
    "langgraph": "langgraph.errors",
    "asyncio": "asyncio",
}


@pytest.mark.parametrize(("package", "name"), _CATEGORIES)
def test_listed_classes_exist_and_are_recognised(package: str, name: str) -> None:
    module = pytest.importorskip(MODULES.get(package, package))
    cls = getattr(module, name)
    subclass = type("Custom", (cls,), {})
    for tested in (cls, subclass):
        assert error_category(tested.__new__(tested)) is _CATEGORIES[package, name]


def test_specific_class_wins_over_its_base() -> None:
    openai = pytest.importorskip("openai")
    assert issubclass(openai.APITimeoutError, openai.APIConnectionError)
    error = openai.APITimeoutError.__new__(openai.APITimeoutError)
    assert error_category(error) is ErrorCategory.TIMEOUT


@pytest.mark.parametrize(
    "error", [ValueError("timeout, rate limit exceeded"), type("TimeoutError", (Exception,), {})()]
)
def test_neither_messages_nor_names_alone_are_interpreted(error: Exception) -> None:
    assert error_category(error) is None
    assert "category" not in describe_error(error, True)


def test_category_is_recorded_without_the_message() -> None:
    assert describe_error(TimeoutError("private"), False) == {
        "type": "TimeoutError",
        "category": "timeout",
    }
    assert error_category(asyncio.CancelledError()) is ErrorCategory.CANCELLED


def test_modules_of_frameworks_are_not_imported() -> None:
    assert not {"agents", "openai", "httpx"} & set(
        vars(importlib.import_module("agentguard.integrations.errors"))
    )
