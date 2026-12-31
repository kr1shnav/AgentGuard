"""Evaluation of datasets: execute or load, check, score, aggregate, and store."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from agentguard.evaluation.datasets import Dataset, SuiteDataset
from agentguard.evaluation.evaluator import Evaluator
from agentguard.evaluation.evaluators import arun_evaluator, run_evaluator
from agentguard.evaluation.judge import model_calls_disabled
from agentguard.evaluation.results import (
    EvaluatedCase,
    Evaluation,
    EvaluationInfo,
    Score,
    ScoreOrigin,
    SummaryBuilder,
    describe_pricing,
)
from agentguard.evaluation.store import EvaluationStore
from agentguard.observability import PricingTable
from agentguard.storage.async_protocol import AsyncStorageBackend
from agentguard.storage.exceptions import TransientStorageError
from agentguard.storage.protocol import StorageBackend
from agentguard.storage.retry import RetryPolicy
from agentguard.testing import AgentTestCase, AgentTestSuite, AsyncCaseRunner, CaseRunner, Executed
from agentguard.testing.runner import AsyncTarget, Target, in_order

OnCase = Callable[[EvaluatedCase], None]


@dataclass(frozen=True)
class EvaluationResult:
    """An evaluation with its cases, in the order of the dataset.

    ``cases`` is empty if the evaluation was made with ``keep_cases=False``.
    """

    evaluation: Evaluation
    cases: tuple[EvaluatedCase, ...] = ()


class _Setup:
    """What the synchronous and the asynchronous runner have in common."""

    def __init__(
        self,
        evaluators: Iterable[Evaluator],
        pricing: PricingTable | None,
        store: EvaluationStore | None,
        allow_model_calls: bool,
        include_content: bool,
    ) -> None:
        self.evaluators = tuple(evaluators)
        for evaluator in self.evaluators:
            if not isinstance(evaluator, Evaluator):
                raise TypeError(f"not an evaluator: {type(evaluator).__name__}")
        counts = Counter(evaluator.label for evaluator in self.evaluators)
        repeated = sorted(label for label, count in counts.items() if count > 1)
        if repeated:
            raise ValueError(f"several evaluators are called {repeated[0]!r}; give them names")
        self.pricing = pricing
        self.store = store
        self.allow_model_calls = allow_model_calls
        self.include_content = include_content

    def begin(
        self,
        dataset: Dataset | AgentTestSuite,
        name: str | None,
        metadata: Mapping[str, Any] | None,
        on_case: OnCase | None,
        keep_cases: bool,
    ) -> _Session:
        if isinstance(dataset, AgentTestSuite):
            dataset = SuiteDataset(dataset)
        info = EvaluationInfo(
            name=name or dataset.info.name,
            dataset=dataset.info,
            evaluators=tuple(evaluator.info for evaluator in self.evaluators),
            includes_content=self.include_content,
            metadata=dict(metadata or {}),
            **describe_pricing(self.pricing),
        )
        return _Session(self, dataset, info, on_case, keep_cases)

    def refusal(self, evaluator: Evaluator, executed: Executed) -> Sequence[Score] | None:
        """Return the scores of an evaluator that must not or cannot be called."""
        if executed.execution is None:
            message = "there is no run to evaluate"
        elif evaluator.origin == ScoreOrigin.MODEL and not self.allow_model_calls:
            message = "model calls are not allowed"
        elif evaluator.origin == ScoreOrigin.MODEL and model_calls_disabled():
            message = "model calls are disabled"
        else:
            return None
        return [evaluator.unavailable(criterion, message) for criterion in evaluator.criteria]


class _Session:
    """One evaluation in progress. Every case is stored before it is reported."""

    def __init__(
        self,
        setup: _Setup,
        dataset: Dataset,
        info: EvaluationInfo,
        on_case: OnCase | None,
        keep_cases: bool,
    ) -> None:
        self.dataset = dataset
        self._setup = setup
        self._info = info
        self._on_case = on_case
        self._keep_cases = keep_cases
        self._summary = SummaryBuilder()
        self._cases: list[EvaluatedCase] = []

    def start(self) -> None:
        if self._setup.store is not None:
            _repeat(self._setup.store.start, Evaluation(info=self._info))

    def save(self, case: EvaluatedCase) -> EvaluatedCase:
        """Store a case and return it as it is reported."""
        if not self._setup.include_content:
            case = case.without_content()
        if self._setup.store is not None:
            _repeat(self._setup.store.add_cases, self._info.id, [case])
        return case

    def report(self, case: EvaluatedCase) -> None:
        self._summary.add(case)
        if self._keep_cases:
            self._cases.append(case)
        if self._on_case is not None:
            self._on_case(case)

    def finish(self) -> EvaluationResult:
        evaluation = Evaluation(
            info=self._info,
            summary=self._summary.build(),
            finished_at=datetime.now(timezone.utc),
        )
        if self._setup.store is not None:
            _repeat(self._setup.store.finish, evaluation)
        return EvaluationResult(evaluation, tuple(self._cases))


class EvaluationRunner:
    """Evaluate the cases of a dataset one at a time.

    Every case is checked as by ``CaseRunner`` and then scored by each evaluator.
    ``storage`` has the traces and is only read. With a ``store``, every result is
    saved at once, so an interrupted evaluation remains there as incomplete.

    Evaluators that call a model are not used unless ``allow_model_calls`` is
    true: their scores are ``unavailable``. With ``include_content=False`` results
    contain no expected and actual values, neither returned nor stored.
    """

    def __init__(
        self,
        storage: StorageBackend,
        evaluators: Iterable[Evaluator] = (),
        *,
        pricing: PricingTable | None = None,
        store: EvaluationStore | None = None,
        allow_model_calls: bool = False,
        include_content: bool = True,
    ) -> None:
        self._setup = _Setup(evaluators, pricing, store, allow_model_calls, include_content)
        self._runner = CaseRunner(storage, pricing=pricing)

    def run(
        self,
        dataset: Dataset | AgentTestSuite,
        target: Target,
        *,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_case: OnCase | None = None,
        keep_cases: bool = True,
    ) -> EvaluationResult:
        """Execute the target for each case and evaluate the recorded runs.

        ``metadata`` describes what is evaluated, such as the version of the
        agent. ``on_case`` is called after each case.

        Raises:
            StorageError: If a run cannot be recorded or read, or a result not be stored.
            TypeError: If the target is asynchronous.
        """
        session = self._setup.begin(dataset, name, metadata, on_case, keep_cases)
        return self._evaluate(session, self._runner.iter_target(session.dataset, target))

    def run_recorded(
        self,
        dataset: Dataset | AgentTestSuite,
        runs: Mapping[str, UUID],
        *,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_case: OnCase | None = None,
        keep_cases: bool = True,
    ) -> EvaluationResult:
        """Evaluate runs that were recorded before, given by case ID.

        Raises:
            StorageError: If a run cannot be read, or a result not be stored.
            ValueError: If ``runs`` has a case ID which is not in the dataset.
        """
        session = self._setup.begin(dataset, name, metadata, on_case, keep_cases)
        _check_case_ids(session.dataset, runs)
        return self._evaluate(session, self._runner.iter_recorded(session.dataset, runs))

    def _evaluate(self, session: _Session, results: Iterable[Executed]) -> EvaluationResult:
        session.start()
        for executed in results:
            scores: list[Score] = []
            for evaluator in self._setup.evaluators:
                found = self._setup.refusal(evaluator, executed)
                if found is None:
                    found = run_evaluator(evaluator, executed.case, executed.execution)
                scores += found
            case = EvaluatedCase(result=executed.result, scores=tuple(scores))
            session.report(session.save(case))
        return session.finish()


class AsyncEvaluationRunner:
    """Asynchronous counterpart of ``EvaluationRunner``, for up to ``concurrency`` cases at once.

    The limit includes the evaluators, so there are never more simultaneous
    judge calls than cases. ``timeout`` limits each call of the target in seconds.
    Results are stored in the order of the cases, so an interruption also loses
    those that waited for an earlier case.
    """

    def __init__(
        self,
        storage: AsyncStorageBackend | StorageBackend,
        evaluators: Iterable[Evaluator] = (),
        *,
        pricing: PricingTable | None = None,
        store: EvaluationStore | None = None,
        allow_model_calls: bool = False,
        include_content: bool = True,
        concurrency: int = 1,
        timeout: float | None = None,
    ) -> None:
        self._setup = _Setup(evaluators, pricing, store, allow_model_calls, include_content)
        self._runner = AsyncCaseRunner(
            storage, pricing=pricing, concurrency=concurrency, timeout=timeout
        )
        self._concurrency = concurrency

    async def run(
        self,
        dataset: Dataset | AgentTestSuite,
        target: AsyncTarget,
        *,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_case: OnCase | None = None,
        keep_cases: bool = True,
    ) -> EvaluationResult:
        """Execute the target for each case. See ``EvaluationRunner.run``."""
        session = self._setup.begin(dataset, name, metadata, on_case, keep_cases)

        async def work(case: AgentTestCase) -> EvaluatedCase:
            return await self._score(await self._runner.execute(case, target))

        return await self._evaluate(session, work)

    async def run_recorded(
        self,
        dataset: Dataset | AgentTestSuite,
        runs: Mapping[str, UUID],
        *,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_case: OnCase | None = None,
        keep_cases: bool = True,
    ) -> EvaluationResult:
        """Evaluate recorded runs. See ``EvaluationRunner.run_recorded``."""
        session = self._setup.begin(dataset, name, metadata, on_case, keep_cases)
        _check_case_ids(session.dataset, runs)

        async def work(case: AgentTestCase) -> EvaluatedCase:
            return await self._score(await self._runner.check(case, runs.get(case.id)))

        return await self._evaluate(session, work)

    async def _score(self, executed: Executed) -> EvaluatedCase:
        scores: list[Score] = []
        for evaluator in self._setup.evaluators:
            found = self._setup.refusal(evaluator, executed)
            if found is None:
                found = await arun_evaluator(evaluator, executed.case, executed.execution)
            scores += found
        return EvaluatedCase(result=executed.result, scores=tuple(scores))

    async def _evaluate(self, session: _Session, work: Any) -> EvaluationResult:
        await asyncio.to_thread(session.start)
        async with aclosing(in_order(session.dataset, work, self._concurrency)) as results:
            async for case in results:
                session.report(await asyncio.to_thread(session.save, case))
        return await asyncio.to_thread(session.finish)


def _repeat(operation: Callable[..., None], *arguments: Any) -> None:
    """Repeat a write for a limited time while the database is locked."""
    for delay in RetryPolicy().delays():
        try:
            return operation(*arguments)
        except TransientStorageError:
            time.sleep(delay)
    operation(*arguments)


def _check_case_ids(dataset: Dataset, runs: Mapping[str, UUID]) -> None:
    unknown = set(runs)
    for case in dataset:
        unknown.discard(case.id)
    if unknown:
        raise ValueError(f"unknown case IDs: {', '.join(sorted(unknown))}")


__all__ = ["AsyncEvaluationRunner", "EvaluationResult", "EvaluationRunner"]
