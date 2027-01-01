"""Commands that test and evaluate agents, and compare the results."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

import typer
from pydantic import ValidationError

from agentguard.cli._common import (
    ForceOption,
    JsonOption,
    OutputOption,
    PricingOption,
    check_output,
    database_url,
    echo,
    echo_json,
    echo_lines,
    fail,
    load_pricing,
    note,
    open_storage,
    parse_metadata,
    parse_run_id,
    write_document,
)
from agentguard.cli._find import EVALUATION_HELP, LATEST, find_evaluation
from agentguard.cli._render_evaluation import (
    render_case,
    render_comparison,
    render_evaluation,
    render_summary,
)
from agentguard.config import DATABASE_URL_ENV, IN_MEMORY_DATABASE_URL
from agentguard.evaluation import (
    AsyncEvaluationRunner,
    Comparison,
    Dataset,
    EvaluatedCase,
    EvaluationRunner,
    Evaluator,
    Tolerance,
    Tolerances,
    Verdict,
    compare_evaluations,
    create_evaluation_store,
    load_dataset,
    load_evaluators_file,
)
from agentguard.storage import StorageError, StorageNotFoundError
from agentguard.testing import (
    AgentTestCase,
    AsyncCaseRunner,
    CaseResult,
    CaseRunner,
    CaseStatus,
    DefinitionError,
    SuiteSummary,
)
from agentguard.testing.cases import unique_keys

_Target = Annotated[
    str | None,
    typer.Option(
        "--target",
        metavar="MODULE:FUNCTION",
        help="Function (case, run_id) that runs your agent. The module is imported and executed.",
    ),
]
_Run = Annotated[
    list[str] | None,
    typer.Option(
        "--run", metavar="CASE=RUN_ID", help="Use a recorded run, by its full ID; repeatable."
    ),
]
_Runs = Annotated[
    Path | None,
    typer.Option("--runs", help="JSON file with an object of recorded run IDs by case ID."),
]
_Functions = Annotated[
    str | None,
    typer.Option(
        metavar="MODULE:NAME", help="Mapping of names to functions for custom assertions."
    ),
]
_Concurrency = Annotated[
    int, typer.Option(min=1, help="Cases at once. A target must be asynchronous.")
]
_Timeout = Annotated[
    float | None, typer.Option(help="Seconds for each call of an asynchronous target.")
]
_Content = Annotated[
    bool,
    typer.Option("--content/--no-content", help="Include expected and actual values in results."),
]


def test(
    ctx: typer.Context,
    suite: Annotated[Path, typer.Argument(help="Suite (.json) or dataset (.jsonl).")],
    target: _Target = None,
    run: _Run = None,
    runs: _Runs = None,
    case: Annotated[list[str] | None, typer.Option(help="Case ID to run; repeatable.")] = None,
    tag: Annotated[list[str] | None, typer.Option(help="Tag to run; repeatable.")] = None,
    functions: _Functions = None,
    pricing: PricingOption = None,
    concurrency: _Concurrency = 1,
    timeout: _Timeout = None,
    content: _Content = True,
    as_json: JsonOption = False,
) -> None:
    """Check an agent, or runs that it recorded, against test cases.

    Exits with 0 only if every case passed, and with 1 otherwise. Results are
    not stored; use evaluate for that.
    """
    table = load_pricing(pricing)
    with _user_code(ctx, as_json):
        dataset = _load_dataset(suite, functions)
        cases = _select(dataset, case or [], tag or [])
        source = _Source.of(target, run, runs, concurrency, timeout, dataset)
        results: list[CaseResult] = []

        def report(result: CaseResult) -> None:
            result = result if content else result.without_content()
            if as_json:
                results.append(result)
            else:
                # Only its status is needed for the summary.
                results.append(result.model_copy(update={"checks": ()}))
                echo_lines(render_case(EvaluatedCase(result=result)))

        with open_storage(database_url(ctx)) as storage, _errors():
            if source.is_async:
                options = {"concurrency": concurrency, "timeout": timeout}
                asyncio.run(_test_async(storage, table, options, cases, source, report))
            else:
                runner = CaseRunner(storage, pricing=table)
                if source.target is not None:
                    executed = runner.iter_target(cases, source.target)
                else:
                    executed = runner.iter_recorded(cases, source.runs)
                for item in executed:
                    report(item.result)
    summary = SuiteSummary.of(result.status for result in results)
    if as_json:
        echo_json(
            {
                "suite": dataset.info.name,
                "summary": {**summary.model_dump(), "pass_rate": summary.pass_rate},
                "cases": [result.model_dump(mode="json") for result in results],
            }
        )
    else:
        echo(render_summary(summary))
    if not summary.successful:
        raise typer.Exit(code=1)


async def _test_async(
    storage: Any,
    pricing: Any,
    options: dict[str, Any],
    cases: Iterable[AgentTestCase],
    source: _Source,
    report: Callable[[CaseResult], None],
) -> None:
    runner = AsyncCaseRunner(storage, pricing=pricing, **options)
    if source.target is not None:
        results = runner.iter_target(cases, source.target)
    else:
        results = runner.iter_recorded(cases, source.runs)
    async for item in results:
        report(item.result)


def evaluate(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Argument(help="Dataset (.jsonl) or suite (.json).")],
    target: _Target = None,
    run: _Run = None,
    runs: _Runs = None,
    evaluators: Annotated[
        Path | None, typer.Option("--evaluators", help="JSON file with built-in evaluators.")
    ] = None,
    evaluator: Annotated[
        list[str] | None,
        typer.Option(
            "--evaluator",
            metavar="MODULE:NAME",
            help="Evaluator defined in Python, such as a model judge; repeatable.",
        ),
    ] = None,
    allow_model_calls: Annotated[
        bool,
        typer.Option(
            "--allow-model-calls",
            help="Let model judges send content to their model, which can cost money.",
        ),
    ] = False,
    name: Annotated[
        str | None, typer.Option(help="Name of the evaluation; default: that of the dataset.")
    ] = None,
    metadata: Annotated[
        list[str] | None,
        typer.Option(help="KEY=VALUE that describes the agent, such as its version; repeatable."),
    ] = None,
    functions: _Functions = None,
    pricing: PricingOption = None,
    concurrency: _Concurrency = 1,
    timeout: _Timeout = None,
    content: _Content = True,
    as_json: JsonOption = False,
) -> None:
    """Check and score an agent, or recorded runs, on a dataset, and store the result.

    Exits with 0 if the evaluation was completed, whatever its results are.
    """
    table = load_pricing(pricing)
    described = parse_metadata(metadata or [], exact=True)
    with _user_code(ctx, as_json):
        cases = _load_dataset(dataset, functions)
        source = _Source.of(target, run, runs, concurrency, timeout, cases)
        scorers = _load_evaluators(evaluators, evaluator or [])

        def report(case: EvaluatedCase) -> None:
            if not as_json:
                echo_lines(render_case(case))

        call: dict[str, Any] = {
            "name": name,
            "metadata": described,
            "on_case": report,
            "keep_cases": as_json,
        }
        url = database_url(ctx)
        with (
            open_storage(url) as storage,
            open_storage(url, create_evaluation_store) as store,
            _errors(),
        ):
            options: dict[str, Any] = {
                "pricing": table,
                "store": store,
                "allow_model_calls": allow_model_calls,
                "include_content": content,
            }
            runner: Any
            if source.is_async:
                runner = AsyncEvaluationRunner(
                    storage, scorers, concurrency=concurrency, timeout=timeout, **options
                )
            else:
                runner = EvaluationRunner(storage, scorers, **options)
            if source.target is not None:
                result = runner.run(cases, source.target, **call)
            else:
                result = runner.run_recorded(cases, source.runs, **call)
            if source.is_async:
                result = asyncio.run(result)
    if as_json:
        echo_json(_evaluation_document(result.evaluation, result.cases))
    else:
        echo("")
        echo_lines(render_evaluation(result.evaluation))


def compare(
    ctx: typer.Context,
    baseline: Annotated[str, typer.Argument(help=EVALUATION_HELP)],
    current: Annotated[str, typer.Argument(help=EVALUATION_HELP)],
    common_cases: Annotated[
        bool,
        typer.Option("--common-cases", help="Compare different datasets by the cases they share."),
    ] = False,
    tolerance: Annotated[
        list[str] | None,
        typer.Option(
            metavar="METRIC=VALUE",
            help="Allowed deviation, absolute (0.05) or relative (10%); repeatable.",
        ),
    ] = None,
    output: OutputOption = None,
    force: ForceOption = False,
    as_json: JsonOption = False,
) -> None:
    """Compare an evaluation with a baseline.

    Exits with 1 if there is a regression, and with 3 if there is none but not
    everything could be compared. Every other failure is 2.
    """
    tolerances = _parse_tolerances(tolerance or [])
    check_output(ctx, output, force)
    stored = open_storage(database_url(ctx), create_evaluation_store, 2, reading=True)
    with stored as store, _errors(2):
        old, new = find_evaluation(store, baseline), find_evaluation(store, current)
        if old.info.id == new.info.id:
            note("both are the same evaluation, so there is nothing to find")
        result = compare_evaluations(
            old,
            store.iter_cases(old.info.id),
            new,
            store.iter_cases(new.info.id),
            tolerances=tolerances,
            common_cases_only=common_cases,
        )
    _check_score_tolerances(tolerances, result)
    document = result.model_dump(mode="json")
    if output is not None:
        write_document(output, document)
    if as_json:
        echo_json(document)
    else:
        echo_lines(render_comparison(result))
    if result.verdict is Verdict.REGRESSION:
        raise typer.Exit(code=1)
    if not result.is_conclusive:
        raise typer.Exit(code=3)


def show_evaluation(
    ctx: typer.Context,
    evaluation: Annotated[str, typer.Argument(help=EVALUATION_HELP)],
    failures: Annotated[
        bool, typer.Option("--failures", help="List only the cases that did not pass.")
    ] = False,
    output: OutputOption = None,
    force: ForceOption = False,
    as_json: JsonOption = False,
) -> None:
    """Show a stored evaluation with its cases."""
    check_output(ctx, output, force)
    statuses = [item for item in CaseStatus if item is not CaseStatus.PASSED] if failures else None
    with open_storage(database_url(ctx), create_evaluation_store, reading=True) as store, _errors():
        found = find_evaluation(store, evaluation)
        if output is not None or as_json:
            document = _evaluation_document(found, store.iter_cases(found.info.id, statuses))
            if output is not None:
                write_document(output, document)
            if as_json:
                echo_json(document)
                return
        cases = store.iter_cases(found.info.id, statuses)
        for case in cases:
            echo_lines(render_case(case))
        echo("")
        echo_lines(render_evaluation(found))


def list_evaluations(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Option(help="Exact name of the evaluations.")] = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 50,
    offset: Annotated[int, typer.Option(min=0, help="Evaluations to skip.")] = 0,
    as_json: JsonOption = False,
) -> None:
    """List stored evaluations, the latest first, with their baseline names."""
    with open_storage(database_url(ctx), create_evaluation_store, reading=True) as store, _errors():
        evaluations = store.list(limit=limit, offset=offset, name=name)
        baselines: dict[UUID, list[str]] = {}
        for label, evaluation_id in store.list_baselines().items():
            baselines.setdefault(evaluation_id, []).append(label)
    if as_json:
        echo_json(
            [
                {**_evaluation_document(item), "baselines": baselines.get(item.info.id, [])}
                for item in evaluations
            ]
        )
        return
    if not evaluations:
        echo("No evaluations found.")
    for item in evaluations:
        names = baselines.get(item.info.id)
        cases = item.summary.cases
        result = f"{cases.passed} of {cases.total} passed" if item.is_complete else "incomplete"
        echo(
            f"Evaluation {item.info.id} | {item.info.name} | "
            f"Started {item.info.started_at.isoformat()} | {result}"
            + (f" | Baseline {', '.join(names)}" if names else "")
        )


def set_baseline(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Name of the baseline, such as main.")],
    evaluation: Annotated[str, typer.Argument(help=EVALUATION_HELP)],
    as_json: JsonOption = False,
) -> None:
    """Give a complete evaluation a baseline name, replacing its previous evaluation."""
    if name == LATEST:
        fail(f"{LATEST} always means the last evaluation; choose another name", code=2)
    with open_storage(database_url(ctx), create_evaluation_store, reading=True) as store, _errors():
        found = find_evaluation(store, evaluation)
        try:
            store.set_baseline(name, found.info.id)
        except ValueError as exc:
            fail(str(exc), code=2)
    if as_json:
        echo_json({"baseline": name, "evaluation_id": str(found.info.id)})
    else:
        echo(f"Baseline {name} is evaluation {found.info.id}.")


COMMANDS: Mapping[str, Callable[..., None]] = {
    "test": test,
    "evaluate": evaluate,
    "compare": compare,
    "show-evaluation": show_evaluation,
    "list-evaluations": list_evaluations,
    "set-baseline": set_baseline,
}


EXAMPLES: Mapping[str, tuple[str, ...]] = {
    "test": (
        "test suite.json --target my_agent:run",
        "test suite.json --target my_agent:run --json",
    ),
    "evaluate": (
        "evaluate suite.json --target my_agent:run --evaluators evaluators.json",
        "evaluate suite.json --run refund=1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed",
    ),
    "compare": (
        "compare main latest",
        "compare main latest --tolerance quality=0.05 --json",
        "compare main latest --output comparison.json",
    ),
    "show-evaluation": ("show-evaluation latest", "show-evaluation main --json"),
    "list-evaluations": ("list-evaluations",),
    "set-baseline": ("set-baseline main 1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed",),
}


class _Source:
    """Where the runs come from: a target, or recorded runs by case ID."""

    def __init__(self, target: Any, runs: dict[str, UUID], is_async: bool) -> None:
        self.target = target
        self.runs = runs
        self.is_async = is_async

    @classmethod
    def of(
        cls,
        target: str | None,
        run: list[str] | None,
        runs: Path | None,
        concurrency: int,
        timeout: float | None,
        dataset: Dataset,
    ) -> _Source:
        if (target is None) == (not run and runs is None):
            fail("give either --target, or recorded runs with --run or --runs", code=2)
        if timeout is not None and not timeout > 0:
            fail("--timeout must be positive", code=2)
        if target is None:
            if timeout is not None:
                fail("--timeout needs a target", code=2)
            known = _load_runs(run or [], runs)
            unknown = set(known) - {case.id for case in dataset}
            if unknown:
                fail(f"unknown case IDs: {', '.join(sorted(unknown))}", code=2)
            return cls(None, known, concurrency > 1)
        function = _import(target, "target")
        if not callable(function):
            fail(f"the target {target} is not callable", code=2)
        is_async = inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
            getattr(function, "__call__", None)
        )
        if not is_async and (concurrency > 1 or timeout is not None):
            fail("--concurrency and --timeout need an asynchronous target", code=2)
        return cls(function, {}, is_async)


def _load_runs(items: list[str], path: Path | None) -> dict[str, UUID]:
    result: dict[str, UUID] = {}
    if path is not None:
        try:
            document = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
        except OSError as exc:
            fail(f"cannot read {path}: {exc.strerror}", code=2)
        except (ValueError, RecursionError):
            fail(f"{path} is not valid JSON or repeats a case ID", code=2)
        if not isinstance(document, dict) or not all(
            isinstance(value, str) for value in document.values()
        ):
            fail(f"{path} must have an object of run IDs by case ID", code=2)
        result = {case_id: parse_run_id(value) for case_id, value in document.items()}
    for item in items:
        # A case ID can contain the separator, a run ID cannot.
        case_id, separator, run_id = item.rpartition("=")
        if not separator:
            fail(f"a run must be CASE=RUN_ID: {item}", code=2)
        if case_id in result:
            fail(f"several runs are given for case {case_id!r}", code=2)
        result[case_id] = parse_run_id(run_id)
    return result


@contextmanager
def _user_code(ctx: typer.Context, as_json: bool) -> Iterator[None]:
    """Prepare for modules of the user, which may print and open the configured database."""
    url, previous = database_url(ctx), os.environ.get(DATABASE_URL_ENV)
    if (url or previous or "").strip() in (":memory:", "sqlite://", IN_MEMORY_DATABASE_URL):
        fail("an in-memory database is not shared with your agent; use a file", code=2)
    directory = os.getcwd()
    added = directory not in sys.path
    if added:
        sys.path.insert(0, directory)
    if url is not None:
        os.environ[DATABASE_URL_ENV] = url
    try:
        if as_json:
            # Standard output is reserved for the document.
            with redirect_stdout(sys.stderr):
                yield
        else:
            yield
    except SystemExit as exc:  # Its code could be 0, which would look like a success.
        fail(f"the evaluated code ended the process with {exc.code!r}")
    finally:
        if added and directory in sys.path:
            sys.path.remove(directory)
        if url is not None:
            if previous is None:
                os.environ.pop(DATABASE_URL_ENV, None)
            else:
                os.environ[DATABASE_URL_ENV] = previous


def _import(reference: str, label: str) -> Any:
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        fail(f"the {label} must be MODULE:NAME: {reference}", code=2)
    try:
        value: Any = importlib.import_module(module)
    except (Exception, SystemExit) as exc:  # The module is code of the user and can raise anything.
        fail(f"cannot import {module}: {type(exc).__name__}: {exc}", code=2)
    try:
        for part in name.split("."):
            value = getattr(value, part)
    except AttributeError:
        fail(f"module {module} has no {name}", code=2)
    return value


def _load_dataset(path: Path, functions: str | None) -> Dataset:
    known = None
    if functions is not None:
        known = _import(functions, "functions")
        if not isinstance(known, Mapping):
            fail(f"{functions} is not a mapping of names to functions", code=2)
    with _definitions(path):
        return load_dataset(path, known)


def _load_evaluators(path: Path | None, references: list[str]) -> list[Evaluator]:
    result: list[Evaluator] = []
    if path is not None:
        with _definitions(path):
            result += load_evaluators_file(path)
    for reference in references:
        value = _import(reference, "evaluator")
        if not isinstance(value, Evaluator):
            fail(f"{reference} is not an Evaluator object", code=2)
        result.append(value)
    labels = [item.label for item in result]
    for label in labels:
        if labels.count(label) > 1:
            fail(f"several evaluators are called {label!r}; give them names", code=2)
    return result


@contextmanager
def _definitions(path: Path) -> Iterator[None]:
    try:
        yield
    except DefinitionError as exc:
        fail(str(exc), code=2)
    except OSError as exc:
        fail(f"cannot read {path}: {exc.strerror}", code=2)


@contextmanager
def _errors(code: int = 1) -> Iterator[None]:
    try:
        yield
    except StorageNotFoundError as exc:
        fail(str(exc), code=2)
    except (StorageError, DefinitionError) as exc:
        fail(str(exc), code=code)


def _select(dataset: Dataset, ids: list[str], tags: list[str]) -> Iterable[AgentTestCase]:
    if not ids and not tags:
        return dataset
    cases, unknown = [], set(ids)
    for case in dataset:
        unknown.discard(case.id)
        if case.id in ids or set(case.tags) & set(tags):
            cases.append(case)
    if unknown:
        fail(f"unknown case IDs: {', '.join(sorted(unknown))}", code=2)
    if not cases:
        fail("no case is selected", code=2)
    return cases


def _parse_tolerances(items: list[str]) -> Tolerances:
    metrics: dict[str, Any] = {}
    scores: dict[str, Any] = {}
    for item in items:
        # The name of a score can contain the separator, a number cannot.
        name, separator, text = item.rpartition("=")
        relative = text.endswith("%")
        try:
            value = float(text.removesuffix("%"))
            tolerance = Tolerance(relative=value / 100) if relative else Tolerance(absolute=value)
        except (ValidationError, ValueError):
            fail(f"a tolerance must be METRIC=NUMBER or METRIC=NUMBER%: {item}", code=2)
        if not separator or not name:
            fail(f"a tolerance must be METRIC=NUMBER or METRIC=NUMBER%: {item}", code=2)
        is_metric = name in Tolerances.model_fields and name != "scores"
        (metrics if is_metric else scores)[name] = tolerance
    return Tolerances(**metrics, scores=scores)


def _check_score_tolerances(tolerances: Tolerances, result: Comparison) -> None:
    """Reject a misspelled metric, which would otherwise have no effect."""
    known = {name for metric in result.metrics for name in (metric.name, metric.evaluator)}
    unknown = [name for name in tolerances.scores if name not in known]
    if unknown:
        fail(f"there is no metric or score {unknown[0]!r} to tolerate", code=2)


def _evaluation_document(evaluation: Any, cases: Iterable[EvaluatedCase] | None = None) -> Any:
    document = {
        **evaluation.model_dump(mode="json"),
        "is_complete": evaluation.is_complete,
    }
    if cases is not None:
        document["cases"] = [case.model_dump(mode="json") for case in cases]
    return document
