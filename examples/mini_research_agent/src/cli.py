"""Command line of the research agent: ``python -m src.cli``."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

import typer

from agentguard.core import AgentGuardError
from agentguard.evaluation import (
    Comparison,
    EvaluatedCase,
    EvaluationResult,
    create_evaluation_store,
)
from agentguard.observability import PricingTable, compute_metrics, load_trace
from agentguard.storage import StorageBackend, create_storage_backend
from agentguard.testing import CheckStatus
from src.agent import AGENT_NAME, AgentError, ResearchAgent, ask, create_agent
from src.config import ConfigurationError, Settings, load_settings
from src.evaluation import BASELINE, CONFIGS, NO_RETRIEVAL, compare, evaluate

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Ask a research agent that uses Gemini. AgentGuard records every question as a run.",
)
NoContent = Annotated[
    bool,
    typer.Option("--no-content", help="Do not store questions, answers, tool data, or errors."),
]
Pricing = Annotated[
    Path | None,
    typer.Option(
        exists=True, dir_okay=False, help="JSON file with prices, such as data/pricing.json."
    ),
]


@app.command("ask")
def ask_once(
    question: Annotated[str, typer.Argument(help="The question, in quotation marks.")],
    no_content: NoContent = False,
    pricing: Pricing = None,
) -> None:
    """Answer one question."""
    with _session(pricing) as (settings, storage, prices):
        if not _answer(create_agent(settings), question, storage, prices, not no_content):
            raise typer.Exit(1)


@app.command()
def chat(no_content: NoContent = False, pricing: Pricing = None) -> None:
    """Answer questions until you enter "exit". Each one is answered on its own."""
    with _session(pricing) as (settings, storage, prices):
        agent = create_agent(settings)
        typer.echo(f'Model: {settings.model}. Enter a question, or "exit".')
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo()
                return
            if question.lower() in ("exit", "quit"):
                return
            if question:
                _answer(agent, question, storage, prices, not no_content)


@app.command("evaluate")
def evaluate_one(
    config: Annotated[str, typer.Option(help=f"One of: {', '.join(CONFIGS)}.")] = BASELINE.name,
    pricing: Pricing = None,
) -> None:
    """Run the evaluation dataset. Exits with 1 if a case did not pass."""
    if config not in CONFIGS:
        raise typer.BadParameter(f"choose one of {', '.join(CONFIGS)}", param_hint="--config")
    with (
        _session(pricing) as (settings, storage, prices),
        create_evaluation_store() as store,
    ):
        result = evaluate(
            create_agent(settings, CONFIGS[config]),
            storage,
            store,
            model=settings.model,
            pricing=prices,
            on_case=_show_case,
        )
    _show_evaluation(result)
    if not result.evaluation.summary.cases.successful:
        raise typer.Exit(1)


@app.command("check-regression")
def check_regression(pricing: Pricing = None) -> None:
    """Compare a version without retrieval, which is worse on purpose, with the original.

    Runs the dataset twice. Exits with 1 if there is a regression, which is expected here,
    and with 3 if none was found but not everything could be compared.
    """
    with (
        _session(pricing) as (settings, storage, prices),
        create_evaluation_store() as store,
    ):
        results = []
        for config in (BASELINE, NO_RETRIEVAL):
            typer.echo(f"Version {config.name}:")
            result = evaluate(
                create_agent(settings, config),
                storage,
                store,
                model=settings.model,
                pricing=prices,
                on_case=_show_case,
            )
            _show_evaluation(result)
            typer.echo()
            results.append(result)
        baseline, current = results
        store.set_baseline(AGENT_NAME, baseline.evaluation.info.id)
    comparison = compare(baseline, current)
    _show_comparison(comparison)
    typer.echo(f"\nDetails: agentguard compare {AGENT_NAME} {current.evaluation.info.id}")
    if comparison.has_regressions:
        raise typer.Exit(1)
    if not comparison.is_conclusive:
        raise typer.Exit(3)


@contextmanager
def _session(
    pricing: Path | None,
) -> Iterator[tuple[Settings, StorageBackend, PricingTable | None]]:
    """Check the settings before anything else, and turn expected errors into messages."""
    try:
        settings = load_settings()
        prices = PricingTable.from_file(pricing) if pricing else None
        with create_storage_backend() as storage:
            yield settings, storage, prices
    except (ConfigurationError, AgentError, AgentGuardError, OSError, ValueError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from None


def _answer(
    agent: ResearchAgent,
    question: str,
    storage: StorageBackend,
    prices: PricingTable | None,
    capture_io: bool,
) -> bool:
    """Print the answer and what was recorded. Return whether there was an answer."""
    run_id = uuid4()
    answered = True
    try:
        typer.echo(ask(agent, question, storage=storage, run_id=run_id, capture_io=capture_io))
    except AgentError as error:
        typer.echo(f"No answer: {error}", err=True)
        answered = False
    typer.echo(f"\nRun ID: {run_id}")
    _show_figures(storage, run_id, prices)
    typer.echo(f"Trace:  agentguard inspect-run {run_id}")
    return answered


def _show_figures(storage: StorageBackend, run_id: UUID, prices: PricingTable | None) -> None:
    metrics = compute_metrics(load_trace(storage, run_id), prices)
    tokens = metrics.tokens
    if tokens.input_tokens is None and tokens.output_tokens is None:
        text = "unavailable"
    else:
        text = f"{_known(tokens.input_tokens)} input, {_known(tokens.output_tokens)} output"
        if not tokens.complete:
            text += f" (incomplete: {tokens.calls_with_usage} of {tokens.calls} calls reported it)"
    typer.echo(f"Tokens: {text}")
    if prices:
        cost = metrics.cost.estimated
        amount = "unavailable" if cost.amount is None else f"{cost.amount:f} {cost.currency}"
        partial = " (incomplete)" if cost.amount is not None and not cost.complete else ""
        typer.echo(f"Cost:   {amount}{partial}, estimated from {prices.source}")


def _show_case(case: EvaluatedCase) -> None:
    typer.echo(f"  {case.status.upper():<12} {case.result.case_id}")
    if case.status == "passed":
        return
    if case.result.error:
        typer.echo(f"    {case.result.error}")
    for check in case.result.checks:
        if check.status is not CheckStatus.PASSED:
            typer.echo(f"    {check.check} {check.status}: {check.message}")
    typer.echo(f"    Trace: agentguard inspect-run {case.result.run_id}")


def _show_evaluation(result: EvaluationResult) -> None:
    summary = result.evaluation.summary
    tokens, cost = summary.total_tokens, summary.estimated_cost
    typer.echo(f"Passed: {summary.cases.passed} of {summary.cases.total}")
    typer.echo(f"Tokens: {'unavailable' if tokens.total is None else f'{tokens.total:.0f}'}")
    if cost.total is not None:
        typer.echo(f"Cost:   {cost.total:f} {cost.currency}, estimated")
    typer.echo(f"Evaluation ID: {result.evaluation.info.id}")


def _show_comparison(comparison: Comparison) -> None:
    typer.echo(f"Compared {comparison.compared_cases} cases.")
    for issue in comparison.issues:
        typer.echo(f"Note: {issue.message}")
    for metric in comparison.metrics:
        values = f"{_number(metric.baseline)} -> {_number(metric.current)}"
        typer.echo(f"  {metric.name:<30} {values:<22} {metric.verdict}")
    for case in comparison.cases:
        typer.echo(f"  Case {case.case_id}: {case.verdict}, {case.reason}")
    typer.echo(f"Result: {comparison.verdict}")


def _known(value: int | None) -> str:
    return "unknown" if value is None else str(value)


def _number(value: object) -> str:
    return "unknown" if value is None else f"{value:.6f}".rstrip("0").rstrip(".")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        # A console with an old code page cannot print every character of an answer.
        stream.reconfigure(errors="backslashreplace")
    app()


if __name__ == "__main__":
    main()
