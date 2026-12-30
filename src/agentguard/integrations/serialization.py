"""Total conversion of arbitrary Python values to JSON-compatible data."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from itertools import islice
from pathlib import PurePath
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from agentguard.integrations.errors import error_category

# Well below the nesting limits of pydantic, json, and deepcopy, which all
# process the result, usually from within an already deep user call stack.
MAX_DEPTH = 64
# Bounds infinite mappings and exponentially expanding shared references.
MAX_NODES = 1_000_000
# Any integer this small is below every permitted int-to-str digit limit.
_SAFE_INT_BITS = 2_000

_NOT_SCALAR = object()

# Metadata is retained even without content capture, and frameworks copy configuration
# values such as ``configurable["api_key"]`` into it.
_CREDENTIAL_KEY = re.compile(
    r"(?i:(api|access|private|signing|encryption)[-_ ]?key|secret|passw(or)?d|passphrase"
    r"|authorization|credential|bearer|cookie|connection[-_ ]?string"
    r"|(^|[-_ ])(token|pwd|jwt|auth)$)|[a-z]Token$"
)
_REDACTED = "[redacted]"


class _LimitExceeded(Exception):
    """Raised internally when a value has more than ``MAX_NODES`` nodes."""


def to_json(value: Any) -> Any:
    """Return a JSON-compatible copy of ``value`` without raising ``Exception``.

    The result is accepted by ``json.dumps(allow_nan=False)`` and encodes as
    UTF-8. Values without a faithful representation, including secrets, cycles,
    and non-finite numbers, become the ``unserializable`` marker.
    """
    try:
        return _Serializer().visit(value, 0)
    except Exception:
        return unserializable(value)


def unserializable(value: Any) -> dict[str, Any]:
    """Return a marker naming only the type of ``value``."""
    return {"__unserializable__": True, "type": type_name(value)}


def type_name(value: Any) -> str:
    """Return the type name of ``value``, even for a hostile metaclass."""
    try:
        return _clean(type(value).__name__)
    except Exception:
        return "object"


def redact(value: Any) -> Any:
    """Replace values stored under credential-like keys in converted JSON data."""
    if isinstance(value, dict):
        return {
            key: _REDACTED if _CREDENTIAL_KEY.search(key) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def describe_error(error: Any, capture_message: bool) -> dict[str, Any]:
    """Return the type, the category if known, and, if requested, the message."""
    result: dict[str, Any] = {"type": type_name(error)}
    category = error_category(error)
    if category is not None:
        result["category"] = category.value
    if capture_message and issubclass(type(error), BaseException):
        try:
            result["message"] = to_json(str(error))
        except Exception:
            result["message"] = unserializable(error)
    return result


class _Serializer:
    """State of one conversion: the current path and the visited node count."""

    def __init__(self) -> None:
        self._path: set[int] = set()
        self._nodes = 0

    def visit(self, value: Any, depth: int) -> Any:
        self._nodes += 1
        if self._nodes > MAX_NODES:
            raise _LimitExceeded
        try:
            scalar = _scalar(value)
            if scalar is not _NOT_SCALAR:
                return scalar
            identity = id(value)
            if depth >= MAX_DEPTH or identity in self._path:
                return unserializable(value)
            self._path.add(identity)
            try:
                return self._container(value, depth + 1)
            finally:
                self._path.discard(identity)
        except _LimitExceeded:
            raise
        except Exception:
            return unserializable(value)

    def _container(self, value: Any, depth: int) -> Any:
        if isinstance(value, BaseModel):
            # serialize_as_any keeps fields of subclasses such as AIMessage.
            return self.visit(value.model_dump(serialize_as_any=True, warnings=False), depth)
        if callable(getattr(type(value), "model_dump", None)):
            return self.visit(value.model_dump(), depth)
        if isinstance(value, Enum):
            return self.visit(value.value, depth)
        if isinstance(value, dict):
            # A native copy is not disturbed by concurrent mutation.
            return self._object(dict.copy(value).items(), depth)
        if isinstance(value, Mapping):
            return self._object(value.items(), depth)
        if is_dataclass(value) and not isinstance(value, type):
            return self._object(((f.name, getattr(value, f.name)) for f in fields(value)), depth)
        if isinstance(value, list):
            return [self.visit(item, depth) for item in list.copy(value)]
        if isinstance(value, (tuple, deque)):
            return [self.visit(item, depth) for item in value]
        if isinstance(value, (set, frozenset)):
            items = [self.visit(item, depth) for item in list(islice(value, MAX_NODES + 1))]
            return sorted(items, key=json.dumps)
        return unserializable(value)

    def _object(self, items: Iterable[tuple[Any, Any]], depth: int) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in items:
            base = unique = _key(key)
            suffix = len(result)
            while unique in result:
                suffix += 1
                unique = f"{base}#{suffix}"
            result[unique] = self.visit(item, depth)
        return result


def _scalar(value: Any) -> Any:
    if value is None or value is True or value is False:
        return value
    # The base type's own conversion ignores overrides in subclasses.
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, int):
        number = int.__int__(value)
        if number.bit_length() > _SAFE_INT_BITS:
            str(number)  # Raises when json.dumps would.
        return number
    if isinstance(value, float):
        real = float.__float__(value)
        return real if math.isfinite(real) else unserializable(value)
    if isinstance(value, (datetime, date, time)):
        return _clean(value.isoformat())
    if isinstance(value, timedelta):
        return timedelta.total_seconds(value)
    if isinstance(value, (UUID, Decimal, PurePath)):
        return _clean(str(value))
    return _NOT_SCALAR


def _key(key: Any) -> str:
    try:
        scalar = _scalar(key.value if isinstance(key, Enum) else key)
        if isinstance(scalar, str):
            return scalar
        if scalar is None or isinstance(scalar, (int, float)):
            return json.dumps(scalar)
    except Exception:
        pass
    return f"<{type_name(key)}>"


def _clean(text: str) -> str:
    """Return an exact ``str`` with lone surrogates escaped."""
    exact = str.__str__(text)
    return exact.encode("utf-8", "backslashreplace").decode("utf-8")
