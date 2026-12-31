"""Run the research assistant, record it with AgentGuard, and show what was recorded.

python examples/demo/run_demo.py [--output DIRECTORY]
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from research_assistant import ask

from agentguard.config import StorageConfig
from agentguard.core import RunStatus
from agentguard.observability import PricingTable, read_trace, write_trace
from agentguard.storage import StorageBackend, create_storage_backend
from agentguard.testing import Execution, load_execution

DEMO = Path(__file__).resolve().parent
DATABASE = "demo.sqlite"
EXPORT = "trace.json"
MARKER = ".agentguard-demo"
# SQLite can leave the last three behind if the demo is interrupted.
OWN_FILES = {MARKER, EXPORT, DATABASE, *(DATABASE + end for end in ("-journal", "-wal", "-shm"))}


@dataclass(frozen=True)
class Scenario:
    title: str
    question: str
    status: RunStatus
    answer: str | None  # Part of the expected answer.
    failed_tools: int


SCENARIOS = (
    Scenario(
        "Success",
        "How wide is the main mirror of the telescope?",
        RunStatus.COMPLETED,
        "2.4 metres",
        0,
    ),
    Scenario(
        "Recovered: the first document is missing, the agent reads the next",
        "When do guided tours for visitors start?",
        RunStatus.COMPLETED,
        "Saturday at 14:00",
        1,
    ),
    Scenario(
        "Intentional failure: the weather station never answers",
        "How strong is the wind on the summit right now?",
        RunStatus.FAILED,
        None,
        1,
    ),
)


class OutputError(Exception):
    """The output directory cannot be used."""


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")  # A path can have any character.
    parser = argparse.ArgumentParser(description="Run and record the AgentGuard demo.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("agentguard-demo"),
        metavar="DIRECTORY",
        help="new or empty directory, or that of an earlier demo (default: %(default)s)",
    )
    output = parser.parse_args().output.absolute()
    try:
        prepare(output)
    except (OutputError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    pricing = PricingTable.from_file(DEMO / "pricing.json")
    print("A research assistant answers three questions. Its model is scripted; the tools,")
    print("errors, and times are real. Tokens are counted words, prices are invented.")
    problems: list[str] = []
    run_ids: list[UUID] = []
    with create_storage_backend(StorageConfig(output / DATABASE)) as storage:
        for number, scenario in enumerate(SCENARIOS, start=1):
            run_id = record(storage, scenario)
            execution = load_execution(storage, run_id, pricing)
            print(f"\n{number}. {scenario.title}")
            show(scenario, execution)
            problems += check(scenario, execution)
            run_ids.append(run_id)
        with (output / EXPORT).open("w", encoding="utf-8", newline="\n") as stream:
            write_trace(storage, run_ids[1], stream, pricing=pricing)
    with (output / EXPORT).open(encoding="utf-8") as stream:
        events = len(read_trace(stream).events or ())

    print(f"\nDatabase:       {output / DATABASE}")
    print(f"Exported run 2: {output / EXPORT} ({events} events)")
    show_commands(output / DATABASE, run_ids)
    for problem in problems:
        print(f"Unexpected: {problem}", file=sys.stderr)
    return 1 if problems else 0


def prepare(output: Path) -> None:
    """Create the directory, or empty that of an earlier demo. Never touch other files."""
    if output.exists() and not output.is_dir():
        raise OutputError(f"{output} is not a directory")
    output.mkdir(parents=True, exist_ok=True)
    present = list(output.iterdir())
    names = {path.name for path in present}
    is_own = MARKER in names and names <= OWN_FILES and all(path.is_file() for path in present)
    if present and not is_own:
        raise OutputError(f"{output} has other files; choose another directory with --output")
    (output / MARKER).write_text("Files here are replaced by run_demo.py.\n", encoding="utf-8")
    for name in OWN_FILES - {MARKER}:
        (output / name).unlink(missing_ok=True)


def record(storage: StorageBackend, scenario: Scenario) -> UUID:
    run_id = uuid4()
    try:
        ask(storage, scenario.question, run_id)
    except TimeoutError:
        pass  # The failed run is recorded, and check() decides whether it was expected.
    return run_id


def show(scenario: Scenario, execution: Execution) -> None:
    metrics, trace = execution.metrics, execution.trace
    print(f"   Question: {scenario.question}")
    if execution.output is not None:
        print(f"   Answer:   {execution.output.text}")
    if trace.error is not None:
        print(f"   Error:    {trace.error.type} [{trace.error.category}]: {trace.error.message}")
    calls = (
        f"{call.name} ({call.status})" if call.status != "completed" else str(call.name)
        for call in execution.content.tool_calls
    )
    print(f"   Tools:    {' > '.join(calls)}")
    duration, cost = metrics.run_duration, metrics.cost.estimated
    price = "unknown" if cost.amount is None else f"{cost.amount.normalize():f} {cost.currency}"
    print(
        f"   Run:      {execution.run.status}, "
        f"{duration.seconds * 1000 if duration else 0:.0f} ms, model calls: {metrics.llm.calls}, "
        f"tokens: {metrics.tokens.total_tokens}, "
        f"cost: {price}"
    )


def check(scenario: Scenario, execution: Execution) -> list[str]:
    """Return what did not go as intended."""
    text = execution.output.text if execution.output else None
    has_answer = text is None if scenario.answer is None else scenario.answer in (text or "")
    failed_tools = sum(tool.failed for tool in execution.metrics.tools)
    checks = {
        f"status {execution.run.status}": execution.run.status is scenario.status,
        f"answer {text!r}": has_answer,
        f"{failed_tools} failed tool calls": failed_tools == scenario.failed_tools,
        f"issues {execution.trace.issues}": not execution.trace.issues,
    }
    return [f"{scenario.title}: {name}" for name, is_right in checks.items() if not is_right]


def show_commands(database: Path, run_ids: list[UUID]) -> None:
    command = f"agentguard --database-url {quote(database)}"
    print("\nNext, list the runs, and look at the recovered and the failed one:")
    print(f"  {command} list-runs --table")
    print(f"  {command} inspect-run {str(run_ids[1])[:8]}")
    print(f"  {command} inspect-run latest --failures")
    print(
        "Then test the agent, and a new version that no longer reads the documents (exits with 1):"
    )
    print(f"  cd {quote(DEMO)}")
    print(f"  {command} test suite.json --target research_assistant:run")
    print(f"  {command} test suite.json --target research_assistant:run_v2")


def quote(path: Path) -> str:
    return f'"{path}"' if os.name == "nt" else shlex.quote(str(path))


if __name__ == "__main__":
    sys.exit(main())
