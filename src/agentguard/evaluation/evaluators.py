"""Built-in deterministic evaluators.

Their scores are reproducible. That does not make them measures of quality:
each says in its description what it computes, and several are only proxies.
If the needed facts were not recorded, a score is ``unavailable``, not 0.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_validator,
)

from agentguard.core.enums import RunStatus
from agentguard.evaluation.evaluator import Evaluator
from agentguard.evaluation.results import Score, ScoreStatus
from agentguard.observability import SpanKind, SpanStatus
from agentguard.observability.pricing import Amount, Currency, format_amount
from agentguard.testing import AgentTestCase, CheckStatus, Execution
from agentguard.testing.assertions import OutputEquals, Texts
from agentguard.testing.cases import parse_definition
from agentguard.testing.results import excerpt, plain
from agentguard.testing.runner import copy_case

_INCOMPLETE_TOOLS = "not every tool call of the run was recorded"


class _OutputEvaluator(Evaluator):
    """Scores the text of the output by one criterion."""

    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        (criterion,) = self.criteria
        missing = self._missing(case)
        if missing:
            return (self.unavailable(criterion, missing),)
        if execution.output is None:
            message = f"no output was recorded; the run is {execution.run.status}"
            return (self.unavailable(criterion, message),)
        text = execution.output.text
        if text is None:
            return (self.unavailable(criterion, "the output has no text"),)
        return (self._evaluate_text(case, text),)

    def _missing(self, case: AgentTestCase) -> str | None:
        """Return what the case lacks for this evaluator."""
        raise NotImplementedError

    def _evaluate_text(self, case: AgentTestCase, text: str) -> Score:
        raise NotImplementedError


class ExactMatch(Evaluator):
    """1 if the output equals the expected output, otherwise 0.

    The comparison is that of the assertion ``output_equals``. The options
    concern texts only.
    """

    type: Literal["exact_match"] = "exact_match"
    ignore_case: bool = False
    ignore_whitespace: bool = False

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("correctness",)

    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        if not case.has_expected_output:
            return (self.unavailable("correctness", "the case has no expected output"),)
        result = OutputEquals(
            expected=case.expected_output,
            ignore_case=self.ignore_case,
            ignore_whitespace=self.ignore_whitespace,
        ).check(execution)
        details = {"expected": result.expected, "actual": result.actual}
        if result.status is CheckStatus.UNAVAILABLE:
            return (self.unavailable("correctness", result.message, details=details),)
        value = 1.0 if result.status is CheckStatus.PASSED else 0.0
        return (self.scored("correctness", value, result.message, details=details),)


class TokenOverlap(_OutputEvaluator):
    """F1 of the words which the output and the expected text have in common.

    This is a proxy for correctness: it knows neither meaning, negation, nor
    word order. Case and punctuation are ignored, repeated words count as often
    as they occur in both. A word is a sequence of letters, digits, and
    underscores, so it is unsuitable for scripts without spaces between words.

    Two blank texts score 1, and a text without words scores 0 against one with
    words. If neither has words but one is not blank, there is nothing to compare.
    """

    type: Literal["token_overlap"] = "token_overlap"

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("correctness",)

    def _missing(self, case: AgentTestCase) -> str | None:
        if not case.has_expected_output:
            return "the case has no expected output"
        if not isinstance(case.expected_output, str):
            return "the expected output is not a text"
        return None

    def _evaluate_text(self, case: AgentTestCase, text: str) -> Score:
        reference = str(case.expected_output)
        actual, expected = Counter(_words(text)), Counter(_words(reference))
        common = (actual & expected).total()
        total = actual.total() + expected.total()
        details = {
            "precision": common / actual.total() if actual else None,
            "recall": common / expected.total() if expected else None,
            "expected": excerpt(reference),
            "actual": excerpt(text),
        }
        if not total and (text.strip() or reference.strip()):
            message = "neither the output nor the expected text has words"
            return self.unavailable("correctness", message, details=details)
        message = f"{common} words in common; {actual.total()} in the output"
        message += f", {expected.total()} expected"
        value = 2 * common / total if total else 1.0
        return self.scored("correctness", value, message, details=details)


class PhraseCoverage(_OutputEvaluator):
    """Share of the different ``reference_phrases`` of the case which the output contains.

    This is a proxy for completeness: a phrase is found literally, also inside
    of a word or a negated sentence, and a paraphrase is not found.
    """

    type: Literal["phrase_coverage"] = "phrase_coverage"
    ignore_case: bool = True

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("completeness",)

    def _missing(self, case: AgentTestCase) -> str | None:
        return None if case.reference_phrases else "the case has no reference phrases"

    def _evaluate_text(self, case: AgentTestCase, text: str) -> Score:
        phrases = tuple(dict.fromkeys(case.reference_phrases))
        missing = [phrase for phrase in phrases if not self._contains(text, phrase)]
        found = len(phrases) - len(missing)
        return self.scored(
            "completeness",
            found / len(phrases),
            f"the output contains {found} of {len(phrases)} reference phrases",
            details={"missing": missing, "actual": excerpt(text)},
        )

    def _contains(self, text: str, part: str) -> bool:
        return part.casefold() in text.casefold() if self.ignore_case else part in text


class ToolSelection(Evaluator):
    """F1 of the set of called tools and the ``expected_tools`` of the case.

    Unlike the check of ``expected_tools``, it also lowers the score for other
    tools. Order, number, arguments, and success of the calls have no influence.
    """

    type: Literal["tool_selection"] = "tool_selection"

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("tool_selection",)

    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        return (self._evaluate(case, execution),)

    def _evaluate(self, case: AgentTestCase, execution: Execution) -> Score:
        expected = set(case.expected_tools)
        if not expected:
            return self.unavailable("tool_selection", "the case has no expected tools")
        if not execution.content.tool_calls_complete:
            return self.unavailable("tool_selection", _INCOMPLETE_TOOLS)
        names = {call.name for call in execution.content.tool_calls}
        called = {name for name in names if name is not None}
        if called != names:
            message = "a tool without a recorded name was called"
            return self.unavailable("tool_selection", message)
        correct = len(called & expected)
        message = f"{correct} of {len(expected)} expected tools were called"
        for label, tools in (("missing", expected - called), ("unexpected", called - expected)):
            if tools:
                message += f"; {label}: {', '.join(sorted(tools))}"
        details = {
            "precision": correct / len(called) if called else None,
            "recall": correct / len(expected),
        }
        value = 2 * correct / (len(called) + len(expected))
        return self.scored("tool_selection", value, message, details=details)


class Efficiency(Evaluator):
    """How far each configured budget was kept: 1 within it, otherwise budget / actual.

    There is one criterion for each budget. Only figures which cover the whole
    run are used. The scores of a run that did not complete are unavailable: it
    used little because it did not do its work.
    """

    type: Literal["efficiency"] = "efficiency"
    max_duration_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_tokens: NonNegativeInt | None = None
    max_cost: Amount | None = None
    currency: Currency | None = None
    max_model_calls: NonNegativeInt | None = None
    max_tool_calls: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.max_cost is None) != (self.currency is None):
            raise ValueError("max_cost and currency must be given together")
        if not self.criteria:
            raise ValueError("at least one budget is required")
        return self

    @property
    def _budgets(self) -> dict[str, Any]:
        budgets = {
            "duration": self.max_duration_seconds,
            "tokens": self.max_tokens,
            "cost": self.max_cost,
            "model_calls": self.max_model_calls,
            "tool_calls": self.max_tool_calls,
        }
        return {criterion: budget for criterion, budget in budgets.items() if budget is not None}

    @property
    def criteria(self) -> tuple[str, ...]:
        return tuple(self._budgets)

    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        status = execution.run.status
        if status is not RunStatus.COMPLETED:
            return [self.unavailable(name, f"the run is {status}") for name in self.criteria]
        figures = execution.figures()
        actual = {
            "duration": figures.duration_seconds,
            "tokens": figures.total_tokens,
            "cost": figures.estimated_cost,
            "model_calls": figures.model_calls,
            "tool_calls": None if figures.tool_calls is None else len(figures.tool_calls),
        }
        return tuple(
            self._compare(criterion, budget, actual[criterion], figures.currency)
            for criterion, budget in self._budgets.items()
        )

    def _compare(self, criterion: str, budget: Any, actual: Any, currency: str | None) -> Score:
        name = criterion.replace("_", " ")
        if actual is None:
            return self.unavailable(criterion, f"{name}: not known for the whole run")
        if criterion == "cost" and currency != self.currency:
            message = f"the cost is known in {currency}, not in {self.currency}"
            return self.unavailable(criterion, message)
        shown = [str(value) for value in (actual, budget)]
        if criterion == "duration":
            shown = [f"{actual:.3f} s", f"{budget:g} s"]
        elif criterion == "cost":
            shown = [f"{format_amount(value)} {currency}" for value in (actual, budget)]
        value = 1.0 if actual <= budget else float(budget / actual)
        return self.scored(criterion, value, f"{name}: {shown[0]}, budget {shown[1]}")


class Reliability(Evaluator):
    """Share of the model and tool calls that did not fail; 0 if the run failed.

    Failures from which the run recovered lower the score. An interruption, for
    example to ask a person, is not a failure.

    The score is unavailable if the run did not end or was cancelled, which does
    not tell whether it worked, if a call has no recorded end, if a step was
    recorded only when it finished or events are missing, because failures could
    be missing too, and if no call was recorded. Calls which an integration never
    reports, such as retries inside of a client, cannot be noticed.
    """

    type: Literal["reliability"] = "reliability"

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("reliability",)

    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        return (self._evaluate(execution),)

    def _evaluate(self, execution: Execution) -> Score:
        status = execution.run.status
        if status is RunStatus.FAILED:
            return self.scored("reliability", 0.0, "the run failed")
        if status is not RunStatus.COMPLETED:
            return self.unavailable("reliability", f"the run is {status}")
        # The conditions for complete tool calls are those for complete model calls.
        if not execution.content.tool_calls_complete:
            return self.unavailable("reliability", "not every operation of the run was recorded")
        models = [span.status for span in execution.trace.spans if span.kind is SpanKind.LLM]
        tools = [call.status for call in execution.content.tool_calls]
        calls = models + tools
        if not calls:
            return self.unavailable("reliability", "no model or tool call was recorded")
        if SpanStatus.INCOMPLETE in calls:
            return self.unavailable("reliability", "the end of a call was not recorded")
        failed = calls.count(SpanStatus.FAILED)
        message = f"{models.count(SpanStatus.FAILED)} of {len(models)} model calls and "
        message += f"{tools.count(SpanStatus.FAILED)} of {len(tools)} tool calls failed"
        return self.scored("reliability", (len(calls) - failed) / len(calls), message)


class ForbiddenContent(Evaluator):
    """0 if one of the regular expressions matches somewhere in the output, otherwise 1.

    It finds only what is listed, so 1 does not mean that the output is safe.
    With ``include_arguments`` the names and values in the arguments of tool
    calls are searched too, each by itself. A match decides the score even if
    other parts were not recorded.

    Patterns are not limited in time, so take them from trusted definitions only.
    """

    type: Literal["forbidden_content"] = "forbidden_content"
    patterns: Texts
    ignore_case: bool = False
    include_arguments: bool = False

    @field_validator("patterns")
    @classmethod
    def _compile(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for number, pattern in enumerate(value, 1):
            try:
                re.compile(pattern)
            except (re.error, OverflowError, RecursionError) as error:
                message = f"pattern {number} is not a regular expression: {error}"
                raise ValueError(message) from None
        return value

    @property
    def criteria(self) -> tuple[str, ...]:
        return ("safety",)

    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        return (self._evaluate(execution),)

    def _evaluate(self, execution: Execution) -> Score:
        texts: list[str] = []
        unknown = None
        if execution.output is None:
            unknown = f"no output was recorded; the run is {execution.run.status}"
        elif execution.output.text is None:
            unknown = "the output has no text"
        else:
            texts.append(execution.output.text)
        if self.include_arguments:
            calls = execution.content.tool_calls
            for call in calls:
                if call.arguments is not None:
                    texts += _texts(call.arguments.value)
            if not execution.content.tool_calls_complete:
                unknown = unknown or _INCOMPLETE_TOOLS
            elif any(call.arguments is None for call in calls):
                unknown = unknown or "the arguments of a tool call were not recorded"
        flags = re.IGNORECASE if self.ignore_case else 0
        matched = [
            pattern
            for pattern in self.patterns
            if any(re.search(pattern, text, flags) for text in texts)
        ]
        message = f"{len(matched)} of {len(self.patterns)} forbidden patterns were found"
        if matched:
            return self.scored("safety", 0.0, message, details={"matched": matched})
        if unknown:
            return self.unavailable("safety", unknown)
        return self.scored("safety", 1.0, message)


EVALUATORS: dict[str, type[Evaluator]] = {
    model.model_fields["type"].default: model
    for model in (
        ExactMatch,
        TokenOverlap,
        PhraseCoverage,
        ToolSelection,
        Efficiency,
        Reliability,
        ForbiddenContent,
    )
}
"""Evaluators by the ``type`` with which a file names them."""


def _parse_evaluator(
    value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> Evaluator:
    if not isinstance(value, Mapping):
        raise ValueError("must be an object with a type")
    kind = value.get("type")
    model = EVALUATORS.get(kind) if isinstance(kind, str) else None
    if model is None:
        raise ValueError(f"unknown evaluator type {kind!r}; known are {', '.join(EVALUATORS)}")
    return model.model_validate(value)


class _Definitions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluators: tuple[Annotated[Evaluator, WrapValidator(_parse_evaluator)], ...]

    @field_validator("evaluators")
    @classmethod
    def _unique(cls, value: tuple[Evaluator, ...]) -> tuple[Evaluator, ...]:
        if not value:
            raise ValueError("there must be at least one evaluator")
        counts = Counter(evaluator.label for evaluator in value)
        repeated = [label for label, count in counts.items() if count > 1]
        if repeated:
            raise ValueError(f"several evaluators are called {repeated[0]!r}; give them names")
        return value


def load_evaluators(text: str | bytes, *, source: str = "evaluators") -> tuple[Evaluator, ...]:
    """Read evaluators from JSON such as ``{"evaluators": [{"type": "exact_match"}]}``.

    Raises:
        DefinitionError: If a definition is not valid or two have the same name.
    """
    return parse_definition(_Definitions, text, source=source).evaluators


def load_evaluators_file(path: str | Path) -> tuple[Evaluator, ...]:
    """Read evaluators from a JSON file in UTF-8.

    Raises:
        DefinitionError: If a definition is not valid or two have the same name.
        OSError: If the file cannot be read.
    """
    return load_evaluators(Path(path).read_bytes(), source=str(path))


def run_evaluator(
    evaluator: Evaluator, case: AgentTestCase, execution: Execution
) -> tuple[Score, ...]:
    """Evaluate an execution. An exception becomes an ``error`` score for each criterion."""
    try:
        return _checked(evaluator, tuple(evaluator.evaluate(*_given(evaluator, case, execution))))
    except (Exception, SystemExit) as error:
        return _failed(evaluator, error)


async def arun_evaluator(
    evaluator: Evaluator, case: AgentTestCase, execution: Execution
) -> tuple[Score, ...]:
    """Evaluate like ``run_evaluator``, without blocking for evaluators that wait."""
    try:
        given = _given(evaluator, case, execution)
        return _checked(evaluator, tuple(await evaluator.aevaluate(*given)))
    except (Exception, SystemExit) as error:
        return _failed(evaluator, error)


def _given(
    evaluator: Evaluator, case: AgentTestCase, execution: Execution
) -> tuple[AgentTestCase, Execution]:
    """Return copies for evaluators of the user, which could change what others see."""
    if type(evaluator).__module__.startswith("agentguard."):
        return case, execution
    return copy_case(case), execution.model_copy(deep=True)


def _checked(evaluator: Evaluator, scores: tuple[Score, ...]) -> tuple[Score, ...]:
    """Reject scores which would be counted for another evaluator or criterion."""
    for score in scores:
        if not isinstance(score, Score):
            raise TypeError(f"an evaluator returned {type(score).__name__}, not Score")
    if sorted(score.criterion for score in scores) == sorted(evaluator.criteria) and all(
        (score.evaluator, score.origin) == (evaluator.label, evaluator.origin) for score in scores
    ):
        return tuple(score.model_copy(update={"details": plain(score.details)}) for score in scores)
    calls = [score.model_call for score in scores if score.model_call is not None]
    message = "the evaluator returned scores which do not match its name, origin, and criteria"
    return _errors(evaluator, message, {}, calls)


def _failed(evaluator: Evaluator, error: BaseException) -> tuple[Score, ...]:
    message = f"the evaluator raised {type(error).__name__}"
    return _errors(evaluator, message, {"reason": str(error)}, [])


def _errors(
    evaluator: Evaluator, message: str, details: dict[str, Any], calls: Sequence[Any]
) -> tuple[Score, ...]:
    # Model calls stay with the scores, so that their usage is counted.
    return tuple(
        Score(
            evaluator=evaluator.label,
            criterion=criterion,
            origin=evaluator.origin,
            status=ScoreStatus.ERROR,
            threshold=evaluator.threshold,
            message=message,
            details=details,
            model_call=calls[index] if index < len(calls) else None,
        )
        for index, criterion in enumerate(evaluator.criteria)
    )


def _words(text: str) -> list[str]:
    # Marks belong to words: without them, many scripts would be split inside of words.
    normalized = unicodedata.normalize("NFC", text.casefold())
    return ["".join(part) for is_word, part in groupby(normalized, _in_word) if is_word]


def _in_word(character: str) -> bool:
    return (
        character.isalnum() or character == "_" or unicodedata.category(character).startswith("M")
    )


def _texts(value: Any) -> Iterator[str]:
    """Yield the names and values in a JSON value."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            pending += [*item.keys(), *item.values()]
        elif isinstance(item, (list, tuple)):
            pending += item
        elif item is not None:
            yield str(item)


__all__ = [
    "EVALUATORS",
    "Efficiency",
    "ExactMatch",
    "ForbiddenContent",
    "PhraseCoverage",
    "Reliability",
    "TokenOverlap",
    "ToolSelection",
    "arun_evaluator",
    "load_evaluators",
    "load_evaluators_file",
    "run_evaluator",
]
