"""The evaluation with scripted answers. They show that the checks work, not how good Gemini is."""

import pytest
from pydantic import SecretStr
from src.agent import create_agent
from src.config import DATA, DEFAULT_MODEL, Settings
from src.evaluation import (
    BASELINE,
    EVALUATORS,
    NO_RETRIEVAL,
    EvaluationAbortedError,
    compare,
    evaluate,
    load_cases,
)

from agentguard.config import StorageConfig
from agentguard.evaluation import Verdict, create_evaluation_store, load_evaluators_file
from agentguard.observability import PricingTable
from agentguard.storage import create_storage_backend

SETTINGS = Settings(SecretStr("test-key"))


def script_good_answers(gemini) -> None:
    gemini.call("search_knowledge_base", query="Voyager 1 heliopause")
    gemini.say("Voyager 1 crossed it on August 25, 2012 [space-001].")
    gemini.call("read_document", document_id="astro-001")
    gemini.say("The mirror has 18 segments and the sunshield five layers [astro-001].")
    gemini.call("calculator", expression="1234 * 5678 + 91011")
    gemini.say("The result is 7,097,663.")
    gemini.call("search_knowledge_base", query="football World Cup 1998")
    gemini.say("I could not find this in the knowledge base.")
    gemini.call("read_document", document_id="astro-999")
    gemini.say("There is no document astro-999.")


@pytest.fixture
def run(tmp_path):
    config = StorageConfig(tmp_path / "runs.sqlite")
    with create_storage_backend(config) as storage, create_evaluation_store(config) as store:

        def start(agent_config, **options):
            agent = create_agent(SETTINGS, agent_config)
            return evaluate(agent, storage, store, model=DEFAULT_MODEL, **options)

        start.store = store
        yield start


def test_dataset_and_evaluators_load() -> None:
    cases = {case.id: case for case in load_cases()}
    assert len(cases) == 5
    used = {name for case in cases.values() for name in case.expected_tools}
    assert used == {"search_knowledge_base", "read_document", "calculator"}
    assert len(load_evaluators_file(EVALUATORS)) == 2


def test_good_answers_pass_and_the_worse_agent_is_a_regression(gemini, run) -> None:
    script_good_answers(gemini)
    prices = PricingTable.from_file(DATA / "pricing.json")
    good = run(BASELINE, pricing=prices)
    assert [case.status for case in good.cases] == ["passed"] * 5, good.cases
    # 10 calls with 100 tokens of input at 0.30 and 10 of output at 2.50 per million.
    assert float(good.evaluation.summary.estimated_cost.total) == pytest.approx(0.00055)

    gemini.say("Voyager 1 crossed it on August 25, 2012.")
    gemini.say("18 segments and 5 layers.")
    gemini.call("calculator", expression="1234 * 5678 + 91011")
    gemini.say("7097663")
    gemini.say("France won.")
    gemini.say("I cannot read astro-999.")
    bad = run(NO_RETRIEVAL, pricing=prices)
    assert [case.status for case in bad.cases] == [
        "failed",
        "failed",
        "passed",
        "failed",
        "failed",
    ]
    comparison = compare(good, bad)
    assert comparison.verdict is Verdict.REGRESSION
    assert comparison.is_conclusive
    metrics = {metric.name: metric for metric in comparison.metrics}
    assert (metrics["pass_rate"].baseline, metrics["pass_rate"].current) == (1, 0.2)


def test_same_answers_are_no_regression(gemini, run) -> None:
    script_good_answers(gemini)
    script_good_answers(gemini)
    comparison = compare(run(BASELINE), run(BASELINE))
    assert not comparison.has_regressions


def test_cost_is_unknown_without_prices(gemini, run) -> None:
    script_good_answers(gemini)
    assert run(BASELINE).evaluation.summary.estimated_cost.total is None


def test_api_error_stops_the_evaluation(gemini, run) -> None:
    gemini.fail(403, "PERMISSION_DENIED", "denied")
    with pytest.raises(EvaluationAbortedError, match="factual-retrieval: .*Check GOOGLE_API_KEY"):
        run(BASELINE)
    assert len(gemini.requests) == 1
    (stored,) = run.store.list()
    assert not stored.is_complete
