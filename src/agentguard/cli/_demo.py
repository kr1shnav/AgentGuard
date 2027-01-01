"""Command that runs the demo of ``examples/demo``."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

import typer

import agentguard
from agentguard.cli._common import (
    JsonOption,
    closed_output,
    database_url,
    echo,
    echo_json,
    fail,
    open_storage,
    write_file,
)
from agentguard.evaluation import (
    Comparison,
    EvaluationResult,
    EvaluationRunner,
    Tolerance,
    Tolerances,
    Verdict,
    compare_evaluations,
    create_evaluation_store,
    load_dataset,
    load_evaluators_file,
)
from agentguard.observability import PricingTable, write_trace
from agentguard.storage import StorageBackend, StorageError
from agentguard.testing import Execution, load_execution

# The same names as in run_demo.py, so that both accept each other's directory.
MARKER, DATABASE, EXPORT = ".agentguard-demo", "demo.sqlite", "trace.json"
BASELINE = "demo"
VERSIONS = ("1", "2")  # The second one has a regression.
# The runs take so little time that a busy computer would look like a regression.
DURATION_TOLERANCE = 2
EXPORTED = 1  # The recovered run has the most to see.


def demo(
    ctx: typer.Context,
    output: Annotated[
        Path,
        typer.Option(
            metavar="DIRECTORY", help="New or empty directory, or that of an earlier demo."
        ),
    ] = Path("agentguard-demo"),
    reset: Annotated[
        bool, typer.Option("--reset", help="Delete the files of an earlier demo first.")
    ] = False,
    as_json: JsonOption = False,
) -> None:
    """Record and evaluate a small agent, and show what AgentGuard finds out.

    It needs no network and no API key: the model is scripted, while the tools,
    errors, and traces are real. A failed run and a regression are part of the demo.

    The demo has a database of its own in the output directory. Another run of the
    demo adds to it, unless you ask for a new one with --reset.
    """
    if database_url(ctx) is not None:
        fail("the demo uses its own database, not --database-url; see --output", code=2)
    source = demo_directory()
    if source is None:
        fail("the files of the demo are missing; install AgentGuard again")
    output = output.expanduser().absolute()
    with _write_errors(output):
        _prepare(output)
        if reset:
            _reset(output)
        with _modules(source) as script:
            document = _run(script, source, output, echo if not as_json else None)
    if as_json:
        echo_json(document)
    for problem in document["problems"]:
        typer.echo(f"Unexpected: {problem}", err=True)
    if not document["ok"]:
        raise typer.Exit(1)


def demo_directory() -> Path | None:
    """Return the files of the demo: part of a wheel, or ``examples/demo`` of a clone."""
    package = Path(agentguard.__file__).resolve().parent
    for directory in (package / "_demo", package.parents[1] / "examples" / "demo"):
        if (directory / "run_demo.py").is_file():
            return directory
    return None


@contextmanager
def _modules(source: Path) -> Iterator[Any]:
    """Import ``run_demo`` and the modules that it needs from their directory."""
    sys.path.insert(0, str(source))
    try:
        yield importlib.import_module("run_demo")
    finally:
        sys.path.remove(str(source))


@contextmanager
def _write_errors(output: Path) -> Iterator[None]:
    try:
        yield
    except BrokenPipeError:  # A program such as "head" closed the output.
        raise
    except StorageError as exc:
        fail(f"{exc}: {output / DATABASE}")
    except OSError as exc:
        fail(f"cannot write {exc.filename or output}: {exc.strerror}")


def _prepare(output: Path) -> None:
    """Create the directory. Refuse one that has files, unless a demo made it."""
    if output.is_symlink() and not output.exists():
        fail(f"{output} is a link to nothing", code=2)
    if output.exists() and not output.is_dir():
        fail(f"{output} is not a directory", code=2)
    marker = output / MARKER
    if output.exists() and any(output.iterdir()) and not marker.is_file():
        fail(f"{output} has other files; choose another directory with --output", code=2)
    for path in (marker, output / DATABASE, output / EXPORT):
        # Writing would change a file somewhere else.
        if path.is_symlink() or (path.exists() and not path.is_file()):
            fail(f"{path} was not made by the demo; choose another directory", code=2)
    output.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        marker.write_text("This directory belongs to the AgentGuard demo.\n", encoding="utf-8")


def _reset(output: Path) -> None:
    """Delete what the demo made. The marker stays, in case that something cannot be deleted."""
    # SQLite can leave the last three behind if the demo is interrupted.
    for name in (DATABASE, EXPORT, *(DATABASE + end for end in ("-journal", "-wal", "-shm"))):
        try:
            (output / name).unlink(missing_ok=True)
        except PermissionError:
            fail(f"cannot delete {output / name}; is another program using it?")


def _run(
    script: Any, source: Path, output: Path, show: Callable[[str], None] | None
) -> dict[str, Any]:
    """Execute everything, and describe it with ``show`` and in the returned document."""
    say = show or (lambda line: None)
    pricing = PricingTable.from_file(source / "pricing.json")
    say("A research assistant answers three questions. Its model is scripted; the tools,")
    say("errors, and times are real. Tokens are counted words, prices are invented.")
    problems: list[str] = []
    runs: list[Execution] = []
    database = str(output / DATABASE)
    with open_storage(database) as storage:
        for number, scenario in enumerate(script.SCENARIOS, start=1):
            run = load_execution(storage, script.record(storage, scenario), pricing)
            runs.append(run)
            problems += script.check(scenario, run)
            if show:
                say("")
                say(f"{number}. {scenario.title}")
                with closed_output():
                    script.show(scenario, run)
                say(f"   Run ID:   {run.run.id}")
        exported = runs[EXPORTED].run.id
        write_file(
            output / EXPORT,
            lambda stream: write_trace(storage, exported, stream, pricing=pricing),
        )
        old, new, comparison = _evaluate(script, source, storage, database, pricing)
    successful = [item.evaluation.summary.cases.successful for item in (old, new)]
    if successful != [True, False] or comparison.verdict is not Verdict.REGRESSION:
        problems.append(f"Evaluation: {comparison.verdict}")
    say("")
    say("4. Evaluation: the agent and a new version of it, with the same test cases")
    for label, result in (("Current:", old), ("New:", new)):
        summary = result.evaluation.summary.cases
        say(f"   {label:<9} {summary.passed} of {summary.total} cases passed")
    say(f"   Result:   {comparison.verdict}")
    for case in comparison.cases:
        say(f"             {case.case_id}: {case.reason}")
    say("")
    say(f"Database:       {output / DATABASE}")
    say(f"Exported run 2: {output / EXPORT}")
    # A short path is easier to read, and works in the directory where the demo was started.
    here = Path.cwd()
    shown = output.relative_to(here) if output.is_relative_to(here) else output
    for line in _commands(script.quote(shown / DATABASE), [item.run.id for item in runs]):
        say(line)
    return {
        "ok": not problems,
        "problems": problems,
        "database": database,
        "export": {"path": str(output / EXPORT), "run_id": str(exported)},
        "runs": [
            _describe(scenario, run) for scenario, run in zip(script.SCENARIOS, runs, strict=True)
        ],
        "evaluations": [
            {
                "id": str(result.evaluation.info.id),
                "agent_version": version,
                "cases": result.evaluation.summary.cases.model_dump(mode="json"),
            }
            for version, result in zip(VERSIONS, (old, new), strict=True)
        ],
        "baseline": BASELINE,
        "comparison": {
            "verdict": comparison.verdict.value,
            "cases": [
                {"case_id": case.case_id, "reason": case.reason} for case in comparison.cases
            ],
        },
    }


def _describe(scenario: Any, run: Execution) -> dict[str, Any]:
    return {
        "id": str(run.run.id),
        "scenario": scenario.title,
        "question": scenario.question,
        "status": run.run.status.value,
        "answer": run.output.text if run.output else None,
        "error": run.trace.error.model_dump(mode="json") if run.trace.error else None,
        "figures": run.figures().model_dump(mode="json"),
    }


def _evaluate(
    script: Any, source: Path, storage: StorageBackend, database: str, pricing: PricingTable
) -> tuple[EvaluationResult, EvaluationResult, Comparison]:
    """Evaluate the current and the new version of the agent, and compare them."""

    def target(version: str) -> Any:
        # Unlike the targets for the command line, this needs no environment variable.
        return lambda case, run_id: script.ask(storage, case.input, run_id, version)

    dataset = load_dataset(source / "suite.json")
    with open_storage(database, create_evaluation_store) as store:
        runner = EvaluationRunner(
            storage, load_evaluators_file(source / "evaluators.json"), pricing=pricing, store=store
        )
        old, new = (
            runner.run(dataset, target(version), metadata={"agent_version": version})
            for version in VERSIONS
        )
        store.set_baseline(BASELINE, old.evaluation.info.id)
    tolerances = Tolerances(duration_seconds=Tolerance(absolute=DURATION_TOLERANCE))
    comparison = compare_evaluations(
        old.evaluation, old.cases, new.evaluation, new.cases, tolerances=tolerances
    )
    return old, new, comparison


def _commands(database: str, runs: list[UUID]) -> Iterator[str]:
    """Return what the user can do next."""
    # A program that "uv run" started is not on the PATH of the shell.
    prefix = "uv run " if "UV_RUN_RECURSION_DEPTH" in os.environ else ""
    command = f"  {prefix}agentguard --database-url {database}"
    _, recovered, failed = (str(run_id)[:8] for run_id in runs)
    yield ""
    yield "Look at what was recorded:"
    yield f"{command} list-runs --table"
    yield f"{command} inspect-run {recovered}"
    yield f"{command} inspect-run {failed} --failures"
    yield f"{command} metrics {recovered}"
    yield ""
    yield "See why the new version is worse (compare exits with 1 for a regression):"
    yield f"{command} show-evaluation latest --failures"
    tolerance = f"--tolerance duration_seconds={DURATION_TOLERANCE}"
    yield f"{command} compare {BASELINE} latest {tolerance}"


__all__ = ["demo", "demo_directory"]
