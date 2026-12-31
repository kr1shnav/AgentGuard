"""The interface of evaluators, which score an execution by criteria."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from agentguard.evaluation.results import (
    EvaluatorInfo,
    Score,
    ScoreOrigin,
    ScoreStatus,
    UnitInterval,
)
from agentguard.testing import AgentTestCase, Execution


class Evaluator(BaseModel, ABC):
    """Scores one execution. Its fields are its configuration, recorded with every result.

    A subclass defines ``type``, ``criteria``, and ``evaluate``. ``version``
    must change whenever the same execution would get another score, because
    results of different versions are not compared. ``name`` distinguishes
    several evaluators of a type and is the type by default. An evaluator which
    calls a model must have the ``origin`` ``model``, so that it can be disabled.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: ClassVar[str] = "1"
    origin: ClassVar[ScoreOrigin] = ScoreOrigin.DETERMINISTIC

    type: str
    name: str | None = None
    threshold: UnitInterval | None = None

    @property
    def label(self) -> str:
        return self.name or self.type

    @property
    def info(self) -> EvaluatorInfo:
        return EvaluatorInfo(
            name=self.label,
            version=self.version,
            origin=self.origin,
            config=self.model_dump(mode="json", exclude={"name"}),
        )

    @property
    @abstractmethod
    def criteria(self) -> tuple[str, ...]:
        """Return the criteria for which ``evaluate`` returns one score each."""

    @abstractmethod
    def evaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        """Return one score for each criterion."""

    async def aevaluate(self, case: AgentTestCase, execution: Execution) -> Sequence[Score]:
        """Evaluate without blocking the event loop, if the evaluator needs to wait."""
        return self.evaluate(case, execution)

    def scored(self, criterion: str, value: float, message: str, **fields: Any) -> Score:
        return self._score(criterion, ScoreStatus.SCORED, message, value=value, **fields)

    def unavailable(self, criterion: str, message: str, **fields: Any) -> Score:
        return self._score(criterion, ScoreStatus.UNAVAILABLE, message, **fields)

    def error(self, criterion: str, message: str, **fields: Any) -> Score:
        return self._score(criterion, ScoreStatus.ERROR, message, **fields)

    def _score(self, criterion: str, status: ScoreStatus, message: str, **fields: Any) -> Score:
        return Score(
            evaluator=self.label,
            criterion=criterion,
            origin=self.origin,
            status=status,
            threshold=self.threshold,
            message=message,
            **fields,
        )


__all__ = ["Evaluator"]
