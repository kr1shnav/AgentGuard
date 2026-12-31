# Testing Agents

A test case describes an input and what an execution of your agent must look like. AgentGuard runs the agent, reads the recorded trace, and checks it. It works with every [integration](tracing.md#what-each-integration-records), because it only sees traces.

Related guides: [evaluators](evaluators.md) give scores instead of a verdict, [datasets](datasets.md) hold many cases, and [regression testing](regression-testing.md) compares results over time. The reasons are in the [evaluation architecture](evaluation-architecture.md).

## Example

The guides use a small agent without a framework or a model. It records its events by hand with fixed times, so that you can repeat the examples. With an integration, the adapter does this for you.

`support_agent.py`:

```python
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agentguard.core import AgentRun, TraceEvent, start_run
from agentguard.storage import create_storage_backend
from agentguard.tracing import TraceRecorder, TracingService

START = datetime(2026, 1, 31, 12, 0, tzinfo=timezone.utc)


def run_agent(case, run_id):
    """The current version: it forgets to look up the order before a refund."""
    if "Refund" in case.input:
        record(run_id, ["refund"], "Refunded order 7.")
    else:
        record(run_id, ["lookup_order"], "Order 7 has shipped.")


def run_new_agent(case, run_id):
    """The next version: refunds are right, but the status is wrong."""
    if "Refund" in case.input:
        record(run_id, ["lookup_order", "refund"], "Refunded order 7.")
    else:
        record(run_id, ["lookup_order"], "Order 7 was lost.")


def record(run_id, tools, answer):
    with create_storage_backend() as storage:
        service = TracingService(storage, TraceRecorder())
        seconds = 0.0

        def add(event_type, step_id=None, **payload):
            nonlocal seconds
            seconds += 0.1
            service.record_event(
                TraceEvent(
                    run_id=run_id,
                    step_id=step_id,
                    sequence=0,  # Replaced by the recorder.
                    event_type=event_type,
                    timestamp=START + timedelta(seconds=seconds),
                    payload=payload,
                )
            )

        run = start_run(AgentRun(id=run_id, agent_name="support"), timestamp=START)
        service.start_run(run)
        add("run_started")
        agent = uuid4()
        add("step_started", agent, name="support", step_kind="agent")
        for tool in tools:
            step = uuid4()
            add("tool_started", step, parent_step_id=str(agent), name=tool, input={"order": 7})
            add("tool_completed", step, output="ok")
        call = uuid4()
        add("llm_started", call, parent_step_id=str(agent), model={"name": "example-small"})
        usage = {"input_tokens": 100, "output_tokens": 10}
        add("llm_completed", call, usage=usage, output=answer)
        add("step_completed", agent, output=answer)
        service.complete_run(run, timestamp=START + timedelta(seconds=seconds))
        add("run_completed")
```

`suite.json`:

```json
{
  "name": "support",
  "assertions": [{"type": "max_tokens", "limit": 1000}],
  "cases": [
    {
      "id": "order-status",
      "input": "Where is order 7?",
      "expected_output": "Order 7 has shipped.",
      "expected_tools": ["lookup_order"]
    },
    {
      "id": "refund",
      "input": "Refund order 7",
      "expected_output": "Refunded",
      "output_match": "contains",
      "tags": ["money"],
      "assertions": [{"type": "tool_sequence", "names": ["lookup_order", "refund"]}]
    }
  ]
}
```

```shell
agentguard --database-url support.sqlite test suite.json --target support_agent:run_agent  # exits with 1
```

```text
PASSED order-status (0.700 s)
FAILED refund (0.700 s)
  tool_sequence failed: the tools were not called in the expected order: refund
  run: 0b9d1b0e-7f43-4b55-9d0e-3f1f6d1c2a10
2 cases: 1 passed, 1 failed
```

`agentguard inspect-run` shows the trace of the failed run.

## Targets

A target is a function `(case, run_id)` which runs your agent once. It must pass `run_id` to the adapter, so that AgentGuard finds the run even if the agent raises. With LangChain, for example:

```text
def run_agent(case, run_id):
    adapter = LangChainAdapter(TracingService(storage, TraceRecorder()))
    adapter.start()
    adapter.observe(agent, run_id=run_id).invoke(case.input)
```

- `case.input` can be any JSON value, and `case.config` has settings for the target. What they mean is up to you.
- An exception, including `SystemExit`, is not an error of the test, because a case can expect a failed run. The run decides. If no run was recorded, or the run is completed although the target raised, the case has the status `error`.
- The recorded run must be complete when the target returns. Close or flush an asynchronous storage which the target opened itself.
- A target can return `AgentOutput(value)`. The value is then checked instead of the recorded output, for example if the adapter does not store content.

`agentguard test` imports the module from the current directory and calls the function. `--database-url` applies to the module too, through `AGENTGUARD_DATABASE_URL`; `create_storage_backend()` without arguments uses it. It must be a file, because an in-memory database is not shared.

## In Python

This and the following Python examples expect `AGENTGUARD_DATABASE_URL=support.sqlite`, which the agent uses as well.

```python
from agentguard.storage import create_storage_backend
from agentguard.testing import (
    AgentTestCase,
    AgentTestSuite,
    CaseRunner,
    MaxDuration,
    ToolCalled,
    custom,
)
from support_agent import run_agent


def is_polite(execution, word="please"):
    assert word in execution.output.text, f"no {word!r}"


suite = AgentTestSuite(
    name="support",
    cases=(
        AgentTestCase(
            id="refund",
            input="Refund order 7",
            assertions=(
                ToolCalled(name="refund", times=1, arguments={"order": 7}),
                MaxDuration(seconds=5),
                custom(is_polite),
            ),
        ),
    ),
)

with create_storage_backend() as storage:
    result = CaseRunner(storage).run(suite, run_agent)

print(result.passed, result.summary)
for check in result.cases[0].checks:
    print(check.check, check.status, check.message, check.details)
```

```text
False total=1 passed=0 failed=1 error=0 inconclusive=0
run_status passed the run is completed {}
tool_called passed 1 calls with these arguments of refund recorded, expected 1 {}
max_duration passed the run took 0.700 s (derived), limit 5 s {}
is_polite failed the assertion function failed {'reason': "no 'please'"}
```

`AsyncCaseRunner` has the same methods for asynchronous targets. It executes up to `concurrency` cases at once and can limit each call with `timeout`; results keep the order of the cases.

## Test cases

| Field | Meaning |
| --- | --- |
| `id` | Required and unique in its suite. Results are compared by it |
| `name`, `description`, `tags`, `metadata` | For people and for selecting cases |
| `input` | Any JSON value for the target |
| `expected_output` | A text or another JSON value |
| `output_match` | `equals` (default), `contains` for a text, or `reference` if only [evaluators](evaluators.md) use it |
| `expected_status` | Status of the run, `completed` by default |
| `expected_tools`, `expected_agents`, `expected_steps` | Names that must occur, in any order and among others |
| `reference_phrases` | For the evaluator `phrase_coverage`; not checked |
| `assertions` | Further [assertions](#assertions) |
| `config` | Settings for the target |

A suite has a `name` and `cases`, and optionally `version`, `description`, `metadata`, `assertions` that apply to every case, and a `config` whose values a case can replace. `schema_version` is 1. The same fields exist in Python and JSON. An unknown field is an error, so a misspelled expectation is not ignored; `DefinitionError` lists every mistake with its place.

## Assertions

| `type` | Class | Passes if | Parameters |
| --- | --- | --- | --- |
| `output_equals` | `OutputEquals` | the output is `expected` | `expected`, `ignore_case`, `ignore_whitespace` |
| `output_contains` | `OutputContains` | it contains the texts | `texts`, `match` (`all` or `any`), `ignore_case` |
| `output_excludes` | `OutputExcludes` | it contains none of them | `texts`, `ignore_case` |
| `output_matches` | `OutputMatches` | a regular expression matches somewhere | `pattern`, `ignore_case` |
| `run_status` | `RunStatusIs` | the run ended like this | `status` |
| `tool_called` | `ToolCalled` | a tool was called, by default at least once | `name`, `times`, `min_times`, `max_times`, `arguments` |
| `only_tools` | `OnlyTools` | no other tool was called | `names` |
| `tool_sequence` | `ToolSequence` | tools were called in this order | `names`, `exact` |
| `agent_executed` | `AgentExecuted` | an agent was active | `name` |
| `step_executed` | `StepExecuted` | a step, such as a graph node, was executed | `name` |
| `span_sequence` | `SpanSequence` | operations started in this order | `spans`, each with a `kind` and an optional `name` |
| `max_duration` | `MaxDuration` | the run took at most this long | `seconds` |
| `max_tokens` | `MaxTokens` | the model calls used at most this many | `limit`, `count` (`total`, `input`, or `output`) |
| `max_cost` | `MaxCost` | the estimated cost is not higher | `amount`, `currency`; needs [prices](metrics.md) |
| `has_metadata` | `HasMetadata` | the run has this metadata | `key`, `value` |
| `no_failures` | `NoFailures` | no operation failed | `allow_recovered` |
| `custom` | `custom()` | your function accepts the execution | `name`, `params`, `version` |

A custom function gets an `Execution` with `run`, `trace`, `metrics`, `output`, and `content.tool_calls`. It returns `True`, `False`, or a `CheckResult`, or it uses `assert`. In a file, it has a name: `{"type": "custom", "name": "is_polite", "params": {"word": "thanks"}}`. Files cannot import code, so you supply the functions as `AgentTestSuite.from_file("suite.json", functions={"is_polite": is_polite})`, or with `--functions MODULE:NAME` as a mapping. Subclass `Assertion` for assertions with their own parameters.

Take patterns from trusted definitions only, because a regular expression can run for a very long time.

## Results

Each check has one status:

| Check | Meaning |
| --- | --- |
| `passed`, `failed` | The recorded facts decide it |
| `unavailable` | They do not, for example because the token usage was not reported |
| `error` | The check itself did not work |

A case is `failed` if a check failed, otherwise `error`, otherwise `inconclusive` if a check was unavailable, otherwise `passed`. Only `passed` is a success, so a limit on cost does not pass because the cost is unknown.

What a trace proves depends on the framework. LangGraph `updates` report nodes when they finish, so a tool call that they contain is proven, but a missing one is not: `tool_called` is then `unavailable`, not `failed`. Use the LangChain adapter for a LangGraph agent to get complete model and tool calls.

`CaseResult` also has the `run_id`, the `run_status`, the `error` if there is no reliable result, `target_error` with the type of an exception of the target, and `figures` with duration, tokens, cost, and tools.

## Recorded runs

An existing run can be checked without executing anything:

```text
agentguard test suite.json --run order-status=RUN_ID --run refund=RUN_ID
agentguard test suite.json --runs runs.json
```

`runs.json` is an object of run IDs by case ID. In Python, use `CaseRunner.check_recorded(suite, runs)`.

## Command

`agentguard test SUITE` accepts a suite or a [dataset](datasets.md). `--case` and `--tag` select cases, `--concurrency` and `--timeout` apply to asynchronous targets, and `--json` prints one JSON document. In that case, everything the agent prints from Python goes to standard error; the output of programs that it starts does not.

```shell
agentguard --database-url support.sqlite test suite.json --target support_agent:run_new_agent --tag money
```

```text
PASSED refund (0.900 s)
1 case: 1 passed
```

The exit code is 0 if every case passed, 1 if not, and 2 if a definition or an option is wrong. Results are not stored; `agentguard evaluate` does that.

## Privacy

Results quote expected and actual values in `expected`, `actual`, `details`, and `target_error_text`, never in `message`. `--no-content` or `without_content()` removes them. Case IDs, names, tags, and names of tools remain. The runs themselves contain what the adapter captured; see `capture_io` of your integration.
