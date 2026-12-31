"""Datasets: named sources of test cases which can be read more than once."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from agentguard.evaluation.results import DatasetInfo
from agentguard.testing.assertions import Name
from agentguard.testing.cases import (
    AgentTestCase,
    AgentTestSuite,
    AnyAssertion,
    DefinitionError,
    Functions,
    JsonObject,
    parse_definition,
    with_defaults,
)

MAX_LINE_BYTES = 16 * 1024 * 1024
MAX_PROBLEMS = 20
_MARK_BYTES = 16

CaseSource = Iterable[AgentTestCase] | Callable[[], Iterable[AgentTestCase]]


class DatasetChangedError(DefinitionError):
    """Raised if a dataset does not yield the cases that were validated."""


@runtime_checkable
class Dataset(Protocol):
    """Cases with an identity.

    Every iteration yields the cases described by ``info``, in the same order
    and with the defaults of the dataset applied, or raises.
    """

    @property
    def info(self) -> DatasetInfo: ...

    def __iter__(self) -> Iterator[AgentTestCase]: ...


class _Seal:
    """The fingerprint of cases, and a short hash of each to recognize it again."""

    def __init__(self) -> None:
        self._total = hashlib.sha256()
        self._marks = bytearray()

    def add(self, case: AgentTestCase) -> None:
        mark = _hash(case)
        self._total.update(mark)
        self._marks += mark[:_MARK_BYTES]

    @property
    def cases(self) -> int:
        return len(self._marks) // _MARK_BYTES

    @property
    def fingerprint(self) -> str:
        return self._total.hexdigest()

    def verify(self, source: str, cases: Iterable[AgentTestCase]) -> Iterator[AgentTestCase]:
        """Yield the cases, but raise instead of yielding one that was not added."""
        number = 0
        for case in cases:
            start = number * _MARK_BYTES
            if self._marks[start : start + _MARK_BYTES] != _hash(case)[:_MARK_BYTES]:
                raise _changed(source, f"case {number + 1} is not the one that was validated")
            number += 1
            yield case
        if number != self.cases:
            raise _changed(source, f"there are {number} cases instead of {self.cases}")


class SuiteDataset:
    """The cases of a suite."""

    def __init__(self, suite: AgentTestSuite) -> None:
        self._suite = suite
        seal = _Seal()
        for case in suite:
            seal.add(case)
        self._info = DatasetInfo(
            name=suite.name,
            version=suite.version,
            fingerprint=seal.fingerprint,
            cases=seal.cases,
            metadata=suite.metadata,
        )

    @property
    def info(self) -> DatasetInfo:
        return self._info

    def __iter__(self) -> Iterator[AgentTestCase]:
        return iter(self._suite)


class CaseDataset:
    """Cases defined in Python.

    ``cases`` are the cases, or a function without arguments which returns them.
    The function is called for every iteration and once for validation, so that
    many cases need not be in memory. It must return equal cases each time.

    Raises:
        DefinitionError: If there is no case, or an ID occurs twice.
    """

    def __init__(
        self,
        name: str,
        cases: CaseSource,
        version: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if callable(cases):
            self._cases: Callable[[], Iterable[AgentTestCase]] = cases
        else:
            known = tuple(cases)
            self._cases = lambda: known
        self._seal = _Seal()
        seen: set[str] = set()
        problems = _Problems(name)
        for number, case in enumerate(self._cases(), start=1):
            if not isinstance(case, AgentTestCase):
                problems.add(f"case {number}: is not an AgentTestCase")
            elif case.id in seen:
                problems.add(f"case {number}: duplicate case ID {case.id!r}")
            else:
                seen.add(case.id)
                self._seal.add(case)
        problems.finish(cases=len(seen))
        self._info = DatasetInfo(
            name=name,
            version=version,
            fingerprint=self._seal.fingerprint,
            cases=self._seal.cases,
            metadata=dict(metadata or {}),
        )

    @property
    def info(self) -> DatasetInfo:
        return self._info

    def __iter__(self) -> Iterator[AgentTestCase]:
        return self._seal.verify(self._info.name, self._cases())


class _Header(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Name | None = None
    version: str | None = None
    description: str | None = None
    assertions: tuple[AnyAssertion, ...] = ()
    config: JsonObject = Field(default_factory=dict)
    metadata: JsonObject = Field(default_factory=dict)


class _HeaderLine(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: _Header


class JsonlDataset:
    """Cases in a UTF-8 file with one JSON object per line, read line by line.

    The first line can be ``{"dataset": {...}}`` with a name, a version, a
    description, metadata, and the common ``assertions`` and ``config``, as in a
    suite. The name is that of the file by default. Blank lines are ignored.

    The whole file is validated on creation. If it changes afterwards, an
    iteration raises before it yields a case that was not validated.

    Raises:
        DefinitionError: If a line is not valid.
        OSError: If the file cannot be read.
    """

    def __init__(self, path: str | Path, functions: Functions | None = None) -> None:
        self._path = Path(path)
        self._functions = functions
        self._info, self._seal, self._state = self._validate()

    @property
    def info(self) -> DatasetInfo:
        return self._info

    def __iter__(self) -> Iterator[AgentTestCase]:
        source = str(self._path)
        try:
            with self._path.open("rb") as file:
                unchanged = _state(file) == self._state
            # Reading it again finds a change before the first case is executed.
            if not unchanged and self._validate()[0] != self._info:
                raise _changed(source, "the file was changed")
            yield from self._seal.verify(source, self._read())
        except DatasetChangedError:
            raise
        except DefinitionError as error:
            raise _changed(source, *error.problems) from None

    def _read(self) -> Iterator[AgentTestCase]:
        with self._path.open("rb") as file:
            reader = _Reader(file, self._functions)
            for _, case in reader:
                if isinstance(case, AgentTestCase):
                    yield case
                else:
                    raise DefinitionError(str(self._path), case)

    def _validate(self) -> tuple[DatasetInfo, _Seal, tuple[int, int]]:
        seal, seen = _Seal(), set[str]()
        problems = _Problems(str(self._path))
        with self._path.open("rb") as file:
            state = _state(file)
            reader = _Reader(file, self._functions)
            for number, case in reader:
                if not isinstance(case, AgentTestCase):
                    for problem in case:
                        problems.add(f"line {number}: {problem}")
                elif case.id in seen:
                    problems.add(f"line {number}: duplicate case ID {case.id!r}")
                else:
                    seen.add(case.id)
                    seal.add(case)
        problems.finish(cases=len(seen))
        info = DatasetInfo(
            name=reader.header.name or self._path.stem,
            version=reader.header.version,
            fingerprint=seal.fingerprint,
            cases=seal.cases,
            metadata=reader.header.metadata,
        )
        return info, seal, state


class _Reader:
    """Yields the number of each line with its case, or with its mistakes."""

    def __init__(self, file: BinaryIO, functions: Functions | None) -> None:
        self.header = _Header()
        self._file = file
        self._functions = functions

    def __iter__(self) -> Iterator[tuple[int, AgentTestCase | list[str]]]:
        first = True
        for number, line in _lines(self._file):
            if line is None:
                yield number, [f"longer than {MAX_LINE_BYTES} bytes"]
            elif first and _is_header(line):
                try:
                    self.header = self._parse(_HeaderLine, line).dataset
                except DefinitionError as error:
                    yield number, _in_line(error)
            else:
                try:
                    case = self._parse(AgentTestCase, line)
                except DefinitionError as error:
                    if _is_header(line):
                        yield number, ["only the first line can describe the dataset"]
                    else:
                        yield number, _in_line(error)
                else:
                    yield number, with_defaults(case, self.header.assertions, self.header.config)
            first = False

    def _parse(self, model: type[Any], line: bytes) -> Any:
        return parse_definition(model, line, functions=self._functions, source="line")


class _Problems:
    """Collects mistakes and raises them together, or as soon as there are too many."""

    def __init__(self, source: str) -> None:
        self._source = source
        self._found: list[str] = []

    def add(self, problem: str) -> None:
        if len(self._found) == MAX_PROBLEMS:
            raise DefinitionError(self._source, [*self._found, "there are more mistakes"])
        self._found.append(problem)

    def finish(self, *, cases: int) -> None:
        if not self._found and not cases:
            self._found.append("there must be at least one case")
        if self._found:
            raise DefinitionError(self._source, self._found)


def load_dataset(path: str | Path, functions: Functions | None = None) -> Dataset:
    """Open a dataset: ``.jsonl`` or ``.ndjson`` with a case per line, or a ``.json`` suite.

    Raises:
        DefinitionError: If it is not valid, or the file has another suffix.
        OSError: If the file cannot be read.
    """
    suffix = Path(path).suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return JsonlDataset(path, functions)
    if suffix == ".json":
        return SuiteDataset(AgentTestSuite.from_file(path, functions=functions))
    raise DefinitionError(str(path), ["the name must end in .json, .jsonl, or .ndjson"])


def _hash(case: AgentTestCase) -> bytes:
    return hashlib.sha256(json.dumps([case.id, case.fingerprint]).encode()).digest()


def _changed(source: str, *problems: str) -> DatasetChangedError:
    return DatasetChangedError(source, ["changed after it was validated", *problems])


def _state(file: BinaryIO) -> tuple[int, int]:
    status = os.fstat(file.fileno())
    return status.st_size, status.st_mtime_ns


def _lines(file: BinaryIO) -> Iterator[tuple[int, bytes | None]]:
    """Yield the lines which are not blank with their numbers, and ``None`` for a too long one."""
    number = 0
    while line := file.readline(MAX_LINE_BYTES + 1):
        number += 1
        if len(line) > MAX_LINE_BYTES:
            while line and not line.endswith(b"\n"):
                line = file.readline(MAX_LINE_BYTES)
            yield number, None
            continue
        if number == 1:
            line = line.removeprefix(b"\xef\xbb\xbf")
        if line.strip():
            yield number, line


def _is_header(line: bytes) -> bool:
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return False
    return isinstance(data, dict) and "dataset" in data


def _in_line(error: DefinitionError) -> list[str]:
    # The JSON parser counts from the start of the line that it was given.
    return [
        problem.replace(" at line 1, column ", " at column ")
        if problem.startswith("not JSON")
        else problem
        for problem in error.problems
    ]


__all__ = [
    "CaseDataset",
    "Dataset",
    "DatasetChangedError",
    "JsonlDataset",
    "SuiteDataset",
    "load_dataset",
]
