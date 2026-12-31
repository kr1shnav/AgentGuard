"""Definitions of test cases and suites, in Python or JSON."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_serializer,
    model_validator,
)

from agentguard.core import exceptions as core
from agentguard.core.enums import RunStatus
from agentguard.testing.assertion import Assertion, AssertionFunction, CustomAssertion
from agentguard.testing.assertions import (
    BUILT_IN,
    AgentExecuted,
    Name,
    OutputContains,
    OutputEquals,
    RunStatusIs,
    StepExecuted,
    Texts,
    ToolCalled,
)

SCHEMA_VERSION = 1
Functions = Mapping[str, AssertionFunction]
_Model = TypeVar("_Model", bound=BaseModel)


class DefinitionError(core.ValidationError):
    """Raised for an unusable definition. ``problems`` has one line for each mistake."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        super().__init__(f"{source}: " + "; ".join(problems))


def _parse_assertion(
    value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> Assertion:
    if isinstance(value, Assertion):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("must be an object with a type")
    kind = value.get("type")
    model = BUILT_IN.get(kind) if isinstance(kind, str) else None
    if model is None:
        raise ValueError(f"unknown assertion type {kind!r}; known are {', '.join(BUILT_IN)}")
    if model is CustomAssertion:
        functions = (info.context or {}).get("functions") or {}
        name = value.get("name")
        if name not in functions:
            raise ValueError(f"no assertion function {name!r} was supplied")
        value = {**value, "function": functions[name]}
    return model.model_validate(value, context=info.context)


def _check_json(value: Any) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("must be a JSON value without NaN or infinity") from None
    return value


def _check_id(value: str) -> str:
    if not value.isprintable() or value != value.strip() or not 0 < len(value) <= 200:
        raise ValueError("must be 1 to 200 printable characters without spaces around them")
    return value


AnyAssertion = Annotated[SerializeAsAny[Assertion], WrapValidator(_parse_assertion)]
Json = Annotated[JsonValue, BeforeValidator(_check_json)]
JsonObject = Annotated[dict[str, JsonValue], BeforeValidator(_check_json)]
Names = tuple[Name, ...]


class _Definition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AgentTestCase(_Definition):
    """One input for an agent with the expectations about its execution.

    ``output_match`` tells what ``expected_output`` is: equal to the output,
    contained in it, or only a ``reference`` for evaluators. The run must have
    ``expected_status``. ``expected_tools``, ``expected_agents``, and
    ``expected_steps`` must occur, in any order and among others. Everything
    else is expressed by ``assertions``.

    ``reference_phrases`` are for evaluators of completeness and not checked.
    ``config`` is passed to the function which runs the agent.
    """

    id: Annotated[str, AfterValidator(_check_id)]
    name: str | None = None
    description: str | None = None
    input: Json = None
    expected_output: Json = None
    output_match: Literal["equals", "contains", "reference"] = "equals"
    expected_status: RunStatus = RunStatus.COMPLETED
    expected_tools: Names = ()
    expected_agents: Names = ()
    expected_steps: Names = ()
    reference_phrases: Texts | tuple[()] = ()
    assertions: tuple[AnyAssertion, ...] = ()
    config: JsonObject = Field(default_factory=dict)
    tags: Names = ()
    metadata: JsonObject = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.has_expected_output and "output_match" in self.model_fields_set:
            raise ValueError("output_match needs an expected_output")
        if self.output_match == "contains" and not (
            isinstance(self.expected_output, str) and self.expected_output
        ):
            raise ValueError("output_match 'contains' needs a text as expected_output")
        self.checks()  # The expectations must be valid assertions.
        return self

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # An expected null is not the same as no expected output.
        data = handler(self)
        if not self.has_expected_output:
            data.pop("expected_output", None)
            data.pop("output_match", None)
        return data

    @property
    def has_expected_output(self) -> bool:
        return "expected_output" in self.model_fields_set

    @property
    def fingerprint(self) -> str:
        """Return a hash of everything which can influence a result."""
        data = self.model_dump(mode="json", exclude={"name", "description", "tags"})
        return digest(data)

    def checks(self) -> tuple[Assertion, ...]:
        """Return all expectations as assertions, the run status first."""
        checks: list[Assertion] = [RunStatusIs(status=self.expected_status)]
        if self.has_expected_output and self.output_match == "equals":
            checks.append(OutputEquals(expected=self.expected_output))
        elif self.has_expected_output and self.output_match == "contains":
            checks.append(OutputContains(texts=(str(self.expected_output),)))
        checks += [ToolCalled(name=name) for name in self.expected_tools]
        checks += [AgentExecuted(name=name) for name in self.expected_agents]
        checks += [StepExecuted(name=name) for name in self.expected_steps]
        return (*checks, *self.assertions)


class AgentTestSuite(_Definition):
    """Named cases with common ``assertions`` and ``config``.

    A value in the ``config`` of a case replaces that of the suite.
    """

    schema_version: Literal[1] = SCHEMA_VERSION
    name: Name
    version: str | None = None
    description: str | None = None
    assertions: tuple[AnyAssertion, ...] = ()
    config: JsonObject = Field(default_factory=dict)
    metadata: JsonObject = Field(default_factory=dict)
    cases: tuple[AgentTestCase, ...]

    @model_validator(mode="after")
    def _check_cases(self) -> Self:
        if not self.cases:
            raise ValueError("there must be at least one case")
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case ID {case.id!r}")
            seen.add(case.id)
        return self

    def __iter__(self) -> Iterator[AgentTestCase]:  # type: ignore[override]
        """Yield the cases, each with the assertions and configuration of the suite."""
        for case in self.cases:
            yield with_defaults(case, self.assertions, self.config)

    def __len__(self) -> int:
        return len(self.cases)

    def select(self, *, ids: tuple[str, ...] = (), tags: tuple[str, ...] = ()) -> Self:
        """Return a suite with the cases that have one of the IDs or tags.

        Raises:
            ValueError: If an ID does not exist or no case is left.
        """
        unknown = set(ids) - {case.id for case in self.cases}
        if unknown:
            raise ValueError(f"unknown case IDs: {', '.join(sorted(unknown))}")
        cases = tuple(case for case in self.cases if case.id in ids or set(case.tags) & set(tags))
        if not cases:
            raise ValueError("no case is selected")
        return self.model_copy(update={"cases": cases})

    @classmethod
    def from_json(
        cls, text: str | bytes, *, functions: Functions | None = None, source: str = "suite"
    ) -> Self:
        """Read a suite from JSON. ``functions`` are the custom assertions it names.

        Raises:
            DefinitionError: If it is not a valid suite.
        """
        return parse_definition(cls, text, functions=functions, source=source)

    @classmethod
    def from_file(cls, path: str | Path, *, functions: Functions | None = None) -> Self:
        """Read a suite from a JSON file in UTF-8.

        Raises:
            DefinitionError: If it is not a valid suite.
            OSError: If the file cannot be read.
        """
        return cls.from_json(Path(path).read_bytes(), functions=functions, source=str(path))


def with_defaults(
    case: AgentTestCase, assertions: tuple[Assertion, ...], config: Mapping[str, Any]
) -> AgentTestCase:
    """Return a case with the common assertions and configuration of its collection."""
    if not assertions and not config:
        return case
    return case.model_copy(
        update={
            "assertions": (*assertions, *case.assertions),
            "config": {**config, **case.config},
        }
    )


def parse_definition(
    model: type[_Model], text: str | bytes, *, functions: Functions | None = None, source: str
) -> _Model:
    """Validate a JSON document. Mistakes are reported with their place in it."""
    try:
        data = json.loads(
            text.decode("utf-8-sig") if isinstance(text, bytes) else text,
            object_pairs_hook=_unique_keys,
        )
    except UnicodeDecodeError:
        raise DefinitionError(source, ["not UTF-8"]) from None
    except json.JSONDecodeError as error:
        place = f"line {error.lineno}, column {error.colno}"
        raise DefinitionError(source, [f"not JSON: {error.msg} at {place}"]) from None
    except (ValueError, RecursionError) as error:
        raise DefinitionError(source, [f"not usable JSON: {error}"]) from None
    try:
        return model.model_validate(data, context={"functions": functions or {}})
    except ValidationError as error:
        raise DefinitionError(source, describe_problems(error)) from None


def describe_problems(error: ValidationError) -> list[str]:
    """Return one line for each mistake, with its place and without quoting the input."""
    return [
        f"{'.'.join(map(str, item['loc'])) or 'definition'}: "
        + item["msg"].removeprefix("Value error, ")
        for item in error.errors(include_url=False, include_input=False)
    ]


def digest(value: Any) -> str:
    """Return the SHA-256 hash of a JSON value, independent of the order of keys."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        keys = [key for key, _ in pairs]
        repeated = next(key for key in keys if keys.count(key) > 1)
        raise ValueError(f"the key {repeated!r} occurs twice in one object")
    return result


__all__ = [
    "AgentTestCase",
    "AgentTestSuite",
    "DefinitionError",
    "describe_problems",
    "digest",
    "parse_definition",
    "with_defaults",
]
