# Evaluators

An evaluator scores an execution by one or more criteria. A [test](testing.md) says whether an expectation was met; a score says how far, and can be aggregated and [compared](regression-testing.md).

## Scores

Every score is between 0 (worst) and 1 (best). It has:

| Field | Meaning |
| --- | --- |
| `evaluator`, `criterion` | What gave the score, and for what |
| `origin` | `deterministic` if it was computed, `model` if a model generated it |
| `status` | `scored`, `unavailable` if the needed facts are not known, or `error` if the evaluator failed |
| `value` | Only with the status `scored` |
| `threshold`, `passed` | Whether the value reaches the threshold; `None` without one |
| `message`, `details` | An explanation. Only `details` quotes content |
| `model_call` | Model, usage, reported cost, and duration of a judge |

A score that is not known is never 0, and means are taken over the known scores only, with their number next to them. With a `threshold`, a lower score fails the case, and a missing score makes it `inconclusive`. Without one, scores only inform.

A score is what its evaluator computes, not the truth about quality. Read the limits below before you act on a number.

## Built-in evaluators

They are deterministic: the same execution always gets the same score.

| `type` | Class | Criterion | Score | Parameters |
| --- | --- | --- | --- | --- |
| `exact_match` | `ExactMatch` | `correctness` | 1 if the output equals `expected_output`, otherwise 0 | `ignore_case`, `ignore_whitespace` |
| `token_overlap` | `TokenOverlap` | `correctness` | F1 of the words in the output and in `expected_output` | |
| `phrase_coverage` | `PhraseCoverage` | `completeness` | Share of `reference_phrases` in the output | `ignore_case` |
| `tool_selection` | `ToolSelection` | `tool_selection` | F1 of the called tools and `expected_tools` | |
| `efficiency` | `Efficiency` | `duration`, `tokens`, `cost`, `model_calls`, `tool_calls` | 1 within the budget, otherwise budget divided by use | `max_duration_seconds`, `max_tokens`, `max_cost`, `currency`, `max_model_calls`, `max_tool_calls` |
| `reliability` | `Reliability` | `reliability` | Share of model and tool calls that did not fail; 0 for a failed run | |
| `forbidden_content` | `ForbiddenContent` | `safety` | 0 if a pattern matches the output, otherwise 1 | `patterns`, `ignore_case`, `include_arguments` |

All of them also have a `name`, which must be unique in an evaluation and is the type by default, and a `threshold`.

Their limits:

- `token_overlap` knows neither meaning nor negation: "It has not shipped" scores high against "It has shipped". It does not suit scripts without spaces between words.
- `phrase_coverage` does not find a paraphrase.
- `tool_selection` ignores order, number, and arguments of the calls. Use [assertions](testing.md#assertions) for these.
- `efficiency` is unavailable for a run that did not complete, because a run that stops early uses little.
- `forbidden_content` finds only what you list. A score of 1 does not mean that an output is safe.
- `tool_selection`, `reliability`, and most budgets need complete model and tool calls, which LangGraph `updates` do not report. The scores are then unavailable.

Nothing built in scores relevance, because no simple computation measures it.

`evaluators.json`:

```json
{
  "evaluators": [
    {"type": "exact_match", "threshold": 1},
    {"type": "tool_selection"},
    {"type": "efficiency", "name": "budget", "max_tokens": 100}
  ]
}
```

## Running an evaluation

```python
from agentguard.evaluation import EvaluationRunner, load_dataset, load_evaluators_file
from agentguard.storage import create_storage_backend
from support_agent import run_agent

with create_storage_backend() as storage:
    runner = EvaluationRunner(storage, load_evaluators_file("evaluators.json"))
    result = runner.run(load_dataset("suite.json"), run_agent)

for score in result.evaluation.summary.scores:
    print(score.evaluator, score.criterion, round(score.mean, 3), score.scored, score.unavailable)
for score in result.cases[1].scores:
    print(score.status, score.message)
```

```text
exact_match correctness 0.5 2 0
tool_selection tool_selection 1.0 1 1
budget tokens 0.909 2 0
scored the output differs from the expected text
unavailable the case has no expected tools
scored tokens: 110, budget 100
```

The target must use the same database as the runner. `run_recorded(dataset, runs)` evaluates existing runs. `AsyncEvaluationRunner` is the counterpart for asynchronous targets, with `concurrency` and `timeout`. Pass a `store` to keep the results; see [regression testing](regression-testing.md). The command `agentguard evaluate` does all of this.

## Your own evaluator

```python
from agentguard.evaluation import Evaluator, run_evaluator
from agentguard.storage import SQLiteStorageBackend
from agentguard.testing import AgentTestCase, load_execution


class Brevity(Evaluator):
    """1 up to ``limit`` characters, then falling."""

    type: str = "brevity"
    limit: int = 10

    @property
    def criteria(self):
        return ("brevity",)

    def evaluate(self, case, execution):
        if execution.output is None or execution.output.text is None:
            return [self.unavailable("brevity", "no text was recorded")]
        length = len(execution.output.text)
        value = min(1.0, self.limit / max(length, 1))
        return [self.scored("brevity", value, f"{length} characters")]


with SQLiteStorageBackend("support.sqlite") as storage:
    execution = load_execution(storage, storage.list_run_ids()[0])

for score in run_evaluator(Brevity(), AgentTestCase(id="a"), execution):
    print(score.criterion, score.value > 0.4, score.origin)
```

```text
brevity True deterministic
```

The fields are recorded with every evaluation as its configuration, so do not put credentials in them. Change `version` when the same execution would get another score. An evaluator that calls a model must set `origin = ScoreOrigin.MODEL`; otherwise it cannot be disabled and its scores look computed. An exception becomes a score with the status `error` and does not stop the evaluation.

## Model judges

A `ModelJudge` asks a model that you supply for a score by one criterion. Use it for qualities such as relevance that cannot be computed.

`judges.py`:

```python
from agentguard.evaluation import JudgeResponse, ModelJudge
from agentguard.observability import TokenUsage


class MyModel:
    """Stands for a client of your provider."""

    name = "example-judge"

    def complete(self, request):
        # Send request.system and request.prompt to your model here.
        return JudgeResponse(
            text='{"score": 4, "explanation": "It answers the question."}',
            model="example-judge",
            usage=TokenUsage(input_tokens=200, output_tokens=20, total_tokens=220),
        )


relevance = ModelJudge(
    name="relevance",
    criterion="relevance",
    instructions="Does the output answer the question in the input?",
    anchors={1: "It is about something else.", 5: "It answers exactly the question."},
    model=MyModel(),
)
```

```shell
agentguard --database-url support.sqlite evaluate suite.json --target support_agent:run_agent --evaluator judges:relevance --allow-model-calls
```

```text
PASSED order-status (0.700 s)
  relevance/relevance, model-generated: 0.75
FAILED refund (0.700 s)
  tool_sequence failed: the tools were not called in the expected order: refund
  relevance/relevance, model-generated: 0.75
  run: 0b9d1b0e-7f43-4b55-9d0e-3f1f6d1c2a10

Evaluation 3f8e8f3c-58f5-4b3c-a0f1-0f4f3f0d7f55
Name: support
Dataset: support, 2 cases
Started: 2026-01-31T12:00:00.000000+00:00
Result: 2 cases: 1 passed, 1 failed
Scores (0 to 1):
  relevance/relevance, model-generated: mean 0.75, lowest 0.75, 2 scored
Mean duration: 0.700 s
Agent tokens: 220
Estimated agent cost: unknown
Judge model calls: 2, tokens: 440
```

The model answers on a scale of whole numbers, 1 to 5 by default (`minimum`, `maximum`), which is mapped to 0 to 1: 4 becomes 0.75.

| Parameter | Meaning |
| --- | --- |
| `criterion`, `instructions` | What to judge, and how |
| `anchors` | Descriptions of points on the scale |
| `include_input`, `include_expected_output` | Whether the model sees them; yes by default |
| `include_tool_calls` | Whether it sees tool names, arguments, and results; no by default |
| `max_content_chars` | More content is not sent, and not cut off either; the score is `unavailable` |
| `model` | An object with a `name` and `complete` or `acomplete` |

### Chat models of LangChain

With the extra `langchain`, any chat model can be a judge. You create it, including its credentials, which AgentGuard neither reads nor stores.

```python
from langchain_core.language_models import FakeListChatModel

from agentguard.evaluation import LangChainJudgeModel, ModelJudge

chat_model = FakeListChatModel(responses=['{"score": 5, "explanation": "Good."}'])
judge = ModelJudge(
    criterion="tone",
    instructions="Is the output friendly?",
    model=LangChainJudgeModel(chat_model, name="example-judge temperature=0"),
)
print(judge.info.origin, judge.info.config["judge_model"])
```

```text
model example-judge temperature=0
```

### Limits of judges

- A judge is not deterministic. Two calls can give different scores, also with a temperature of 0.
- It can be wrong, prefer long or familiar answers, and be influenced by the text it judges. The prompt separates data from instructions, but nothing prevents a prompt injection reliably. Do not use a judge as the only safeguard.
- Compare its scores with those of people before you rely on them, and prefer deterministic checks where they are possible.
- Its `name` identifies the model in results. Include settings such as the temperature, so that evaluations with other settings are not compared.
- An answer without the required form, or with a score outside of the scale, is an `error`. It is not repaired, and the model is not asked again.

### Model calls, cost, and privacy

- No model is called unless you pass `allow_model_calls=True` or `--allow-model-calls`. Otherwise the scores of judges are `unavailable`. Tests never call one.
- `AGENTGUARD_DISABLE_MODEL_CALLS=1` disables all judges whatever the code says, for example in CI. Only an empty value, `0`, `false`, `no`, and `off` leave them enabled.
- Usage, reported cost, and the number of calls are recorded separately from those of the agent, also for unusable answers.
- A judge sends the output, and what the table above includes, to the provider of your model. This is the only part of AgentGuard that sends anything anywhere.
- A judge returns a score. It cannot change the recorded run, and its call is not part of it. If you enabled tracing for the whole process, as LangSmith does, that tracing still sees the call.
- The explanation of a judge can quote content. It is in `details`, which `include_content=False` leaves out.
