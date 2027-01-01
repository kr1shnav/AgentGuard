"""Evaluate the agent on a dataset, and compare a changed version with the original.

Every case calls Gemini. Nothing here contains results or answers of the model.
"""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from agentguard.evaluation import (
    Comparison,
    Dataset,
    EvaluatedCase,
    EvaluationResult,
    EvaluationRunner,
    SQLiteEvaluationStore,
    Tolerance,
    Tolerances,
    compare_evaluations,
    load_dataset,
    load_evaluators_file,
)
from agentguard.observability import PricingTable
from agentguard.storage import StorageBackend
from agentguard.testing import AgentTestCase, Execution
from src.agent import (
    AgentConfig,
    AgentError,
    ModelCallError,
    ResearchAgent,
    ask,
)
from src.config import DATA

DATASET = DATA / "evaluation_dataset.json"
EVALUATORS = DATA / "evaluators.json"

BASELINE = AgentConfig()
# Worse on purpose: it cannot search or read, and is told to answer from memory.
NO_RETRIEVAL = AgentConfig(
    name="no-retrieval",
    instructions="You are a helpful assistant. Answer briefly from your own knowledge.",
    tools=("calculator",),
)
CONFIGS = {config.name: config for config in (BASELINE, NO_RETRIEVAL)}

# Gemini's response times vary much more than the 20 % that AgentGuard tolerates by default.
TOLERANCES = Tolerances(duration_seconds=Tolerance(absolute=10), total_tokens=Tolerance(relative=1))


class EvaluationAbortedError(AgentError):
    """Gemini could not be called, so the results would not tell anything about the agent."""


def recovered_tool_failure(execution: Execution, tool: str) -> None:
    """Assertion of the dataset: a call of the tool failed, and the run completed."""
    statuses = [call.status for call in execution.content.tool_calls if call.name == tool]
    assert "failed" in statuses, f"no failed call of {tool}"
    assert execution.run.status == "completed", "the run did not complete"


FUNCTIONS = {"recovered_tool_failure": recovered_tool_failure}


def load_cases() -> Dataset:
    return load_dataset(DATASET, FUNCTIONS)


def evaluate(
    agent: ResearchAgent,
    storage: StorageBackend,
    store: SQLiteEvaluationStore,
    *,
    model: str,
    pricing: PricingTable | None = None,
    on_case: Callable[[EvaluatedCase], None] | None = None,
) -> EvaluationResult:
    """Run the agent on every case, and store the traces and the results.

    Raises:
        EvaluationAbortedError: If a call of Gemini failed. The stored evaluation
            remains incomplete, so that it is not taken for a result.
    """

    def target(case: AgentTestCase, run_id: UUID) -> None:
        ask(agent, case.input, storage=storage, run_id=run_id)

    def check(case: EvaluatedCase) -> None:
        if on_case:
            on_case(case)
        if case.result.target_error == ModelCallError.__name__:
            raise EvaluationAbortedError(
                f"The evaluation was stopped at {case.result.case_id}: "
                f"{case.result.target_error_text}"
            )

    runner = EvaluationRunner(
        storage, load_evaluators_file(EVALUATORS), pricing=pricing, store=store
    )
    return runner.run(
        load_cases(),
        target,
        name=f"mini-research-agent/{agent.config.name}",
        metadata={"agent_config": agent.config.name, "model": model},
        on_case=check,
    )


def compare(baseline: EvaluationResult, current: EvaluationResult) -> Comparison:
    return compare_evaluations(
        baseline.evaluation,
        baseline.cases,
        current.evaluation,
        current.cases,
        tolerances=TOLERANCES,
    )
