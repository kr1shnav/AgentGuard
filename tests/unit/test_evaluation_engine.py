"""Evaluation of datasets: scoring, storage, content, model calls, and interruptions."""

import asyncio
import threading

import pytest
from evaluation_support import PRICING, llm, record

from agentguard.core import RunStatus
from agentguard.evaluation import (
    AsyncEvaluationRunner,
    CaseDataset,
    EvaluationRunner,
    Evaluator,
    ExactMatch,
    JudgeResponse,
    ModelJudge,
    SQLiteEvaluationStore,
    TokenOverlap,
    Verdict,
    compare_evaluations,
)
from agentguard.observability import TokenUsage
from agentguard.storage import SQLiteStorageBackend, StorageError, TransientStorageError
from agentguard.testing import AgentTestCase, AgentTestSuite

SECRET = "the secret answer"


class FakeModel:
    name = "fake"

    def __init__(self, together=1):
        self.calls, self.active, self.most, self.together = 0, 0, 0, together
        self.barrier = None
        self.lock = threading.Lock()

    def complete(self, request):
        with self.lock:
            self.calls += 1
        return JudgeResponse(
            text='{"score": 5, "explanation": "fine"}',
            usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
        )

    async def acomplete(self, request):
        self.active += 1
        self.most = max(self.most, self.active)
        self.barrier = self.barrier or asyncio.Barrier(self.together)
        await asyncio.wait_for(self.barrier.wait(), 20)
        self.active -= 1
        return self.complete(request)


class Broken(Evaluator):
    type: str = "broken"

    @property
    def criteria(self):
        return ("x",)

    def evaluate(self, case, execution):
        raise RuntimeError(SECRET)


def judge(model, **fields):
    return ModelJudge(criterion="quality", instructions="Is it good?", model=model, **fields)


def dataset(*ids, **fields):
    cases = [AgentTestCase(id=i, input=i, expected_output=SECRET, **fields) for i in ids]
    return CaseDataset("questions", cases, version="1")


@pytest.fixture
def traces():
    backend = SQLiteStorageBackend()
    yield backend
    backend.close()


@pytest.fixture
def results():
    with SQLiteEvaluationStore() as store:
        yield store


def save(traces, run_id=None, **options):
    options = {"output": SECRET, **options}
    run, events = record(llm(), run_id=run_id, **options)
    traces.save_run(run)
    for event in events:
        traces.save_event(event)
    return run.id


@pytest.fixture(params=["sync", "async"])
def evaluate(request, traces):
    """Evaluate with either runner. The target is ``(case, run_id)`` and synchronous."""

    def run(data, target=None, evaluators=(), *, runs=None, **options):
        names = ("name", "metadata", "on_case", "keep_cases")
        call = {key: options.pop(key) for key in names if key in options}
        target = target or (lambda case, run_id: save(traces, run_id) and None)
        if request.param == "sync":
            runner = EvaluationRunner(traces, evaluators, **options)
            if runs is not None:
                return runner.run_recorded(data, runs, **call)
            return runner.run(data, target, **call)

        async def atarget(case, run_id):
            return target(case, run_id)

        runner = AsyncEvaluationRunner(traces, evaluators, concurrency=3, **options)
        if runs is not None:
            return asyncio.run(runner.run_recorded(data, runs, **call))
        return asyncio.run(runner.run(data, atarget, **call))

    return run


def test_scores_are_aggregated_and_stored(evaluate, results) -> None:
    seen = []
    result = evaluate(
        dataset("a", "b", "c", "d"),
        evaluators=[ExactMatch(threshold=1), TokenOverlap()],
        store=results,
        pricing=PRICING,
        name="nightly",
        metadata={"agent_version": "7"},
        on_case=lambda case: seen.append(case.result.case_id),
    )
    evaluation = result.evaluation
    assert seen == [case.result.case_id for case in result.cases] == ["a", "b", "c", "d"]
    assert evaluation.is_complete and evaluation.summary.cases.passed == 4
    assert [(s.evaluator, s.scored, s.mean) for s in evaluation.summary.scores] == [
        ("exact_match", 4, 1),
        ("token_overlap", 4, 1),
    ]
    assert evaluation.summary.total_tokens.total == 60
    assert evaluation.info.name == "nightly"
    assert evaluation.info.metadata == {"agent_version": "7"}
    assert evaluation.info.pricing_fingerprint
    assert results.get(evaluation.info.id) == evaluation
    assert tuple(results.iter_cases(evaluation.info.id)) == result.cases


def test_evaluation_does_not_change_the_trace(evaluate, traces) -> None:
    run_id = save(traces)
    before = (traces.get_run(run_id), traces.get_trace(run_id).events)
    evaluate(
        dataset("a"),
        runs={"a": run_id},
        evaluators=[judge(FakeModel()), Broken()],
        allow_model_calls=True,
    )
    assert (traces.get_run(run_id), traces.get_trace(run_id).events) == before
    assert traces.list_run_ids() == (run_id,)


def test_judges_are_not_called_unless_allowed(evaluate) -> None:
    model = FakeModel()
    result = evaluate(dataset("a"), evaluators=[judge(model), ExactMatch()])
    refused, exact = result.cases[0].scores
    assert (refused.status, refused.message) == ("unavailable", "model calls are not allowed")
    assert (model.calls, exact.value, result.evaluation.summary.judge.calls) == (0, 1, 0)

    result = evaluate(dataset("a"), evaluators=[judge(model)], allow_model_calls=True)
    assert (model.calls, result.cases[0].scores[0].origin) == (1, "model")
    assert result.evaluation.summary.judge.total_tokens == 3


def test_environment_overrides_the_permission(evaluate, monkeypatch) -> None:
    monkeypatch.setenv("AGENTGUARD_DISABLE_MODEL_CALLS", "1")
    model = FakeModel()
    result = evaluate(dataset("a"), evaluators=[judge(model)], allow_model_calls=True)
    assert (model.calls, result.cases[0].scores[0].status) == (0, "unavailable")


def test_failures_stay_with_their_case(evaluate, traces) -> None:
    def target(case, run_id):
        if case.id == "missing":
            return
        if case.id == "failed":
            save(traces, run_id, status=RunStatus.FAILED)
            raise ValueError(SECRET)
        save(traces, run_id)

    model = FakeModel()
    result = evaluate(
        dataset("missing", "failed", "good"),
        target,
        [ExactMatch(), Broken(), judge(model)],
        allow_model_calls=True,
    )
    assert [case.status for case in result.cases] == ["error", "failed", "passed"]
    assert {score.message for score in result.cases[0].scores} == {"there is no run to evaluate"}
    assert [score.status for score in result.cases[1].scores] == [
        "unavailable",
        "error",
        "unavailable",
    ]
    assert model.calls == 1
    assert result.evaluation.is_complete


def test_without_content(evaluate, results) -> None:
    result = evaluate(
        dataset("a"),
        evaluators=[ExactMatch(), Broken()],
        store=results,
        include_content=False,
    )
    stored = results.get(result.evaluation.info.id)
    (case,) = results.iter_cases(stored.info.id)
    assert not stored.info.includes_content
    for item in (*result.cases, case, stored):
        assert SECRET not in item.model_dump_json()


def test_interrupted_evaluation_stays_incomplete(evaluate, traces, results) -> None:
    def target(case, run_id):
        if case.id == "c":
            raise StorageError("disk full")
        save(traces, run_id)

    with pytest.raises(StorageError, match="disk full"):
        evaluate(dataset("a", "b", "c"), target, store=results)
    (evaluation,) = results.list()
    assert not evaluation.is_complete
    assert [c.result.case_id for c in results.iter_cases(evaluation.info.id)] == ["a", "b"]
    with pytest.raises(StorageError, match="not complete"):
        results.set_baseline("main", evaluation.info.id)


def test_failing_callback_leaves_the_stored_case(evaluate, results) -> None:
    def stop(case):
        raise KeyError("stop")

    with pytest.raises(KeyError):
        evaluate(dataset("a", "b"), store=results, on_case=stop)
    (evaluation,) = results.list()
    assert not evaluation.is_complete
    assert len(list(results.iter_cases(evaluation.info.id))) == 1


def test_recorded_runs(evaluate, traces) -> None:
    runs = {"a": save(traces), "b": save(traces, output="other")}
    result = evaluate(dataset("a", "b", "c"), runs=runs, evaluators=[ExactMatch()])
    assert [case.status for case in result.cases] == ["passed", "failed", "error"]
    with pytest.raises(ValueError, match="unknown case IDs: x"):
        evaluate(dataset("a"), runs={"x": runs["a"]})


def test_cases_need_not_be_kept(evaluate, results) -> None:
    result = evaluate(dataset("a", "b"), store=results, keep_cases=False)
    assert result.cases == ()
    assert result.evaluation.summary.cases.total == 2


def test_suite_is_a_dataset(evaluate) -> None:
    suite = AgentTestSuite(name="s", cases=(AgentTestCase(id="a"),))
    assert evaluate(suite).evaluation.info.dataset.name == "s"


def test_invalid_evaluators(traces) -> None:
    for runner in (EvaluationRunner, AsyncEvaluationRunner):
        with pytest.raises(ValueError, match="several evaluators are called 'exact_match'"):
            runner(traces, [ExactMatch(), ExactMatch(ignore_case=True)])
        with pytest.raises(TypeError, match="not an evaluator"):
            runner(traces, [ExactMatch])


def test_concurrency_limits_judges(traces) -> None:
    model = FakeModel(together=3)
    ids = [str(number) for number in range(9)]
    runs = {i: save(traces) for i in ids}
    runner = AsyncEvaluationRunner(traces, [judge(model)], allow_model_calls=True, concurrency=3)
    result = asyncio.run(runner.run_recorded(dataset(*ids), runs))
    assert [case.result.case_id for case in result.cases] == ids
    assert model.most == 3


def test_regression_between_two_evaluations(evaluate, traces) -> None:
    def worse(case, run_id):
        save(traces, run_id, output="nonsense" if case.id == "b" else SECRET)

    data = dataset("a", "b")
    before, after = (evaluate(data, target, [ExactMatch()]) for target in (None, worse))
    comparison = compare_evaluations(before.evaluation, before.cases, after.evaluation, after.cases)
    assert comparison.verdict is Verdict.REGRESSION
    assert [case.case_id for case in comparison.cases] == ["b"]
    same = compare_evaluations(before.evaluation, before.cases, before.evaluation, before.cases)
    assert same.verdict is Verdict.NO_SIGNIFICANT_CHANGE


class Calling(Evaluator):
    """An evaluator of a user which calls a model by itself."""

    origin = "model"
    type: str = "calling"

    @property
    def criteria(self):
        return ("x",)

    def evaluate(self, case, execution):
        raise AssertionError("must not be called")


def test_disabling_model_calls_covers_every_model_evaluator(evaluate, monkeypatch) -> None:
    monkeypatch.setenv("AGENTGUARD_DISABLE_MODEL_CALLS", "enabled")  # Unclear, so disabled.
    result = evaluate(dataset("a"), evaluators=[Calling()], allow_model_calls=True)
    assert result.cases[0].scores[0].message == "model calls are disabled"


class Meddling(Evaluator):
    type: str = "meddling"

    @property
    def criteria(self):
        return ("x",)

    def evaluate(self, case, execution):
        if case.id == "exit":
            raise SystemExit(0)
        execution.run.metadata["changed"] = True
        execution.content.output.value["n"] = 2
        case.expected_output["n"] = 2
        return [self.scored("x", 1, "", details={"odd": object()})]


def test_evaluators_cannot_change_or_end_the_evaluation(evaluate, traces, results) -> None:
    cases = [AgentTestCase(id=i, expected_output={"n": 1}) for i in ("exit", "change")]
    runs = {case.id: save(traces, output={"n": 1}) for case in cases}
    result = evaluate(
        CaseDataset("d", cases), runs=runs, evaluators=[Meddling(), ExactMatch()], store=results
    )
    assert [case.scores[0].status for case in result.cases] == ["error", "scored"]
    assert [case.scores[1].value for case in result.cases] == [1, 1]
    assert result.evaluation.is_complete


def test_huge_reported_usage(evaluate, traces, results) -> None:
    def target(case, run_id):
        run, events = record(llm(10**400, 1), run_id=run_id)
        traces.save_run(run)
        for event in events:
            traces.save_event(event)

    first = evaluate(dataset("a"), target, store=results)
    assert first.evaluation.summary.total_tokens.known == 1
    assert first.evaluation.summary.total_tokens.total is None
    second = evaluate(dataset("a"), store=results)
    for old, new in ((first, second), (second, first)):
        compare_evaluations(old.evaluation, old.cases, new.evaluation, new.cases)


def test_writes_are_repeated_while_the_database_is_locked(evaluate, results, monkeypatch) -> None:
    monkeypatch.setattr("agentguard.evaluation.engine.time.sleep", lambda delay: None)
    original, failures = results.add_cases, []

    def add_cases(*arguments):
        if len(failures) < 2:
            failures.append(1)
            raise TransientStorageError("locked")
        original(*arguments)

    monkeypatch.setattr(results, "add_cases", add_cases)
    assert evaluate(dataset("a", "b"), store=results).evaluation.is_complete
    assert len(failures) == 2


def test_two_broken_evaluations_are_not_unchanged(evaluate) -> None:
    def crash(case, run_id):
        raise RuntimeError

    first, second = (evaluate(dataset("a", "b"), crash) for _ in range(2))
    comparison = compare_evaluations(first.evaluation, first.cases, second.evaluation, second.cases)
    assert comparison.verdict is Verdict.INCOMPARABLE
    assert not comparison.is_conclusive
