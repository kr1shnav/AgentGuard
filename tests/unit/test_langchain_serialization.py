import json
import threading
from collections import deque
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from pydantic import BaseModel, Field, SecretBytes, SecretStr

from agentguard.integrations.langchain import serialization
from agentguard.integrations.langchain.serialization import MAX_DEPTH, to_json

SECRET = "sk-very-secret"


def marker(name: str) -> dict[str, Any]:
    return {"__unserializable__": True, "type": name}


def check(value: Any) -> Any:
    """Convert ``value`` and verify the guarantees made for every result."""
    result = to_json(value)
    text = json.dumps(result, allow_nan=False, ensure_ascii=False)
    text.encode("utf-8")
    assert json.loads(text) == result
    assert deepcopy(result) == result
    return result


class Color(Enum):
    RED = "red"
    PAIR = (1, 2)


class Level(IntEnum):
    HIGH = 3


class Mode(StrEnum):
    FAST = "fast"


class LoudStr(str):
    def __str__(self) -> str:
        raise RuntimeError("str")

    __repr__ = __str__


class LoudInt(int):
    def __int__(self) -> int:
        raise RuntimeError("int")

    __repr__ = __str__ = __int__


class LoudFloat(float):
    def __float__(self) -> float:
        raise RuntimeError("float")

    __repr__ = __float__


@dataclass
class Point:
    x: int
    child: Any = None


class Base(BaseModel):
    kind: str = "base"


class Derived(Base):
    extra_field: int = 7


class Holder(BaseModel):
    item: Base
    key: SecretStr = SecretStr(SECRET)
    hidden: str = Field(default=SECRET, exclude=True)
    anything: Any = None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        (1, 1),
        (1.5, 1.5),
        ("héllo", "héllo"),
        ("a\ud800b", "a\\ud800b"),
        (LoudStr("text"), "text"),
        (LoudInt(4), 4),
        (LoudFloat(2.5), 2.5),
        (Color.RED, "red"),
        (Color.PAIR, [1, 2]),
        (Level.HIGH, 3),
        (Mode.FAST, "fast"),
        (datetime(2026, 1, 1), "2026-01-01T00:00:00"),
        (datetime(2026, 1, 1, tzinfo=timezone.utc), "2026-01-01T00:00:00+00:00"),
        (date(2026, 1, 1), "2026-01-01"),
        (timedelta(minutes=1), 60.0),
        (Decimal("1.10"), "1.10"),
        (UUID(int=1), str(UUID(int=1))),
        (PurePosixPath("a/b"), "a/b"),
        ((1, [2]), [1, [2]]),
        (deque([1]), [1]),
        ({3, 1, 2}, [1, 2, 3]),
        (frozenset({"b", "a"}), ["a", "b"]),
        (Point(1, Point(2)), {"x": 1, "child": {"x": 2, "child": None}}),
        (float("nan"), marker("float")),
        (float("-inf"), marker("float")),
        (10**5000, marker("int")),
        (b"bytes", marker("bytes")),
        (SecretStr(SECRET), marker("SecretStr")),
        (SecretBytes(SECRET.encode()), marker("SecretBytes")),
        (Point, marker("type")),
        ((n for n in (1,)), marker("generator")),
        (threading.Lock(), marker("lock")),
        (ValueError(SECRET), marker("ValueError")),
    ],
    ids=lambda value: type(value).__name__,
)
def test_conversion(value: Any, expected: Any) -> None:
    result = check(value)
    assert result == expected
    assert type(result) is type(expected)


def test_keys_are_strings_and_collisions_keep_every_value() -> None:
    result = check(
        {
            1: "a",
            "1": "b",
            None: "c",
            (1, 2): "d",
            (3,): "e",
            Color.RED: "f",
            "\udfff": "g",
            1.5: "h",
            float("nan"): "i",
            b"k": "j",
        }
    )
    assert sorted(result.values()) == list("abcdefghij")
    assert {"1", "null", "<tuple>", "red", "\\udfff", "1.5", "<bytes>"} <= set(result)


def test_pydantic_keeps_subclass_fields_and_hides_secrets() -> None:
    result = check(Holder(item=Derived(), anything={"nested": SecretStr(SECRET)}))
    assert result == {
        "item": {"kind": "base", "extra_field": 7},
        "key": marker("SecretStr"),
        "anything": {"nested": marker("SecretStr")},
    }


class BrokenMapping(Mapping[str, Any]):
    def __getitem__(self, key: str) -> Any:
        raise RuntimeError(SECRET)

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError(SECRET)

    def __len__(self) -> int:
        return 1


class BrokenTuple(tuple):
    def __iter__(self) -> Iterator[Any]:
        raise RuntimeError(SECRET)


class BrokenDump:
    def model_dump(self) -> Any:
        raise RuntimeError(SECRET)


class SelfDump:
    def model_dump(self) -> Any:
        return self


class EndlessDump:
    def model_dump(self) -> Any:
        return EndlessDump()


class Opaque:
    def __getattribute__(self, name: str) -> Any:
        raise RuntimeError(SECRET)

    def __repr__(self) -> str:
        raise RuntimeError(SECRET)

    __str__ = __repr__


@dataclass
class BrokenDataclass:
    value: int = field(init=False)


class HostileMeta(type):
    @property
    def __name__(cls) -> str:  # type: ignore[override]
        raise RuntimeError(SECRET)


class HostileType(metaclass=HostileMeta):
    pass


@pytest.mark.parametrize(
    ("value", "name"),
    [
        (BrokenMapping(), "BrokenMapping"),
        (BrokenTuple((1,)), "BrokenTuple"),
        (BrokenDump(), "BrokenDump"),
        (SelfDump(), "SelfDump"),
        (EndlessDump(), "EndlessDump"),
        (Opaque(), "Opaque"),
        (BrokenDataclass(), "BrokenDataclass"),
        (HostileType(), "object"),
        (MagicMock(spec=dict), "MagicMock"),
        (SimpleNamespace(key=SECRET), "SimpleNamespace"),
    ],
    ids=lambda value: value if type(value) is str else "",
)
def test_hostile_values_become_markers_without_affecting_siblings(value: Any, name: str) -> None:
    assert check({"bad": value, "good": 1}) == {"bad": marker(name), "good": 1}


def test_cycles_are_marked_but_shared_references_are_not() -> None:
    shared = {"a": [1]}
    loop: list[Any] = [shared, shared]
    loop.append(loop)
    assert check(loop) == [shared, shared, marker("list")]

    model = Holder(item=Base())
    model.anything = model
    assert check(model)["anything"] == marker("Holder")


def test_extreme_depth_is_bounded() -> None:
    value: Any = "leaf"
    for _ in range(100_000):
        value = [value]
    result = check(value)
    for _ in range(MAX_DEPTH):
        (result,) = result
    assert result == marker("list")


def test_exponential_and_infinite_values_terminate(monkeypatch: pytest.MonkeyPatch) -> None:
    class Endless(BrokenMapping):
        def items(self) -> Any:
            return (("key", n) for n in iter(int, 1))

    monkeypatch.setattr(serialization, "MAX_NODES", 1_000)
    value: Any = [1]
    for _ in range(50):
        value = [value, value]
    assert check(value) == marker("list")
    assert check(Endless()) == marker("Endless")


def test_dict_mutated_during_conversion_is_a_snapshot() -> None:
    target: dict[str, Any] = {}

    class Mutator:
        def model_dump(self) -> str:
            target[f"new{len(target)}"] = 1
            return "dumped"

    target.update(first=Mutator(), second=Mutator())
    assert check(target) == {"first": "dumped", "second": "dumped"}


def test_process_control_exceptions_propagate() -> None:
    class Interrupt:
        def model_dump(self) -> Any:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        to_json([Interrupt()])
