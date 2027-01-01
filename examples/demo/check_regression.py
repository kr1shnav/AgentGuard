"""Compare a new version of the research assistant with the current one.

python examples/demo/check_regression.py [--candidate run|run_v2] [--output DIRECTORY]

Exits with 0 if nothing is worse, 1 for a regression, 2 if the check cannot be made,
and 3 if no regression was found but not everything could be compared.

To use this in your project, replace the targets and the three JSON files.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from research_assistant import run, run_v2

from agentguard.config import DATABASE_URL_ENV, StorageConfig
from agentguard.core import AgentGuardError
from agentguard.evaluation import (
    Comparison,
    EvaluationRunner,
    Tolerance,
    Tolerances,
    compare_evaluations,
    create_evaluation_store,
    load_dataset,
    load_evaluators_file,
)
from agentguard.observability import PricingTable
from agentguard.storage import create_storage_backend

DEMO = Path(__file__).resolve().parent
DATABASE = "regression.sqlite"
REPORT = "regression.json"
CURRENT = run
CANDIDATES = {"run": run, "run_v2": run_v2}
# Runs of the demo take so little time that a busy computer would look like a regression.
TOLERANCES = Tolerances(duration_seconds=Tolerance(absolute=2))


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")  # A path can have any character.
    parser = argparse.ArgumentParser(description="Look for a regression in the AgentGuard demo.")
    parser.add_argument(
        "--candidate",
        choices=CANDIDATES,
        default="run_v2",
        help="version to compare with the current one, which is run (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("agentguard-regression"),
        metavar="DIRECTORY",
        help="new or empty directory, or that of an earlier check (default: %(default)s)",
    )
    arguments = parser.parse_args()
    output = arguments.output.absolute()
    try:
        prepare(output)
        comparison = check(output / DATABASE, arguments.candidate)
        report = comparison.model_dump_json(indent=2) + "\n"
        (output / REPORT).write_text(report, encoding="utf-8", newline="\n")
    except (OSError, ValueError, AgentGuardError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    show(comparison, arguments.candidate)
    print(f"\nDatabase: {output / DATABASE}")
    print(f"Report:   {output / REPORT}")
    if comparison.has_regressions:
        return 1
    return 0 if comparison.is_conclusive else 3


def prepare(output: Path) -> None:
    """Create the directory. Refuse one with files, unless an earlier check made it."""
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"{output} is not a directory")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not (output / DATABASE).is_file():
        raise FileExistsError(f"{output} has other files; choose another directory with --output")


def check(database: Path, candidate: str) -> Comparison:
    """Evaluate both versions, store the results, and compare them."""
    config = StorageConfig(database)
    os.environ[DATABASE_URL_ENV] = str(config.database_url)  # The targets record there.
    dataset = load_dataset(DEMO / "suite.json")
    with create_storage_backend(config) as storage, create_evaluation_store(config) as store:
        runner = EvaluationRunner(
            storage,
            load_evaluators_file(DEMO / "evaluators.json"),
            pricing=PricingTable.from_file(DEMO / "pricing.json"),
            store=store,
        )
        old = runner.run(dataset, CURRENT, metadata={"target": CURRENT.__name__})
        store.set_baseline("main", old.evaluation.info.id)
        new = runner.run(dataset, CANDIDATES[candidate], metadata={"target": candidate})
    return compare_evaluations(
        old.evaluation, old.cases, new.evaluation, new.cases, tolerances=TOLERANCES
    )


def show(comparison: Comparison, candidate: str) -> None:
    print(f"Compared {candidate} with {CURRENT.__name__} on {comparison.compared_cases} cases.")
    print("The model of this demo is scripted, and its prices are invented.\n")
    for issue in comparison.issues:
        print(f"Note: {issue.message}")
    for metric in comparison.metrics:
        values = f"{number(metric.baseline)} -> {number(metric.current)}"
        print(f"  {metric.name:<30} {values:<22} {metric.verdict}")
    for case in comparison.cases:
        print(f"  Case {case.case_id}: {case.verdict}, {case.reason}")
    print(f"\nResult: {comparison.verdict}")


def number(value: object) -> str:
    return "unknown" if value is None else f"{value:.6f}".rstrip("0").rstrip(".")


if __name__ == "__main__":
    sys.exit(main())
