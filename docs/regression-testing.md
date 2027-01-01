# Regression Testing

An evaluation that was stored can be the baseline for later ones. The comparison tells for each metric and case whether it became better or worse.

## Workflow

The example uses the agent, the [evaluators](evaluators.md), and the [dataset](datasets.md) of the other guides. Evaluate the current version and give the result a name:

```shell
agentguard --database-url support.sqlite evaluate questions.jsonl --target support_agent:run_agent --evaluators evaluators.json --json
agentguard --database-url support.sqlite set-baseline main EVALUATION_ID
```

`EVALUATION_ID` is printed by `evaluate` and `list-evaluations`. Its first characters, or `latest` for the newest evaluation, work too. Then evaluate the next version and compare:

```shell
agentguard --database-url support.sqlite evaluate questions.jsonl --target support_agent:run_new_agent --evaluators evaluators.json --json
```

```shell
agentguard --database-url support.sqlite compare main EVALUATION_ID  # exits with 1
```

```text
Baseline: support-questions (3f8e8f3c-58f5-4b3c-a0f1-0f4f3f0d7f55), 2026-01-31T12:00:00.000000+00:00
Current: support-questions (3f8e8f3c-58f5-4b3c-a0f1-0f4f3f0d7f55), 2026-01-31T12:00:00.000000+00:00
Compared cases: 2

Metrics:
  pass_rate: 0.5 -> 0.5, no significant change
  duration_seconds: 0.7 -> 0.8, +14.3%, no significant change
  total_tokens: 220 -> 220, no significant change
  estimated_cost: incomparable: neither evaluation has a value
  tool_failure_rate: 0 -> 0, no significant change
  tool_calls: 2 -> 3, +50.0%, changed
  budget/tokens: 0.9091 -> 0.9091, no significant change
  exact_match/correctness: 1 -> 0.5, -50.0%, REGRESSION
  tool_selection/tool_selection: 0.8333 -> 1, +20.0%, improvement

Cases:
  order-status: REGRESSION: the status changed from passed to failed
  refund: improvement: the status changed from failed to passed; tools [refund] -> [lookup_order, refund]

Result: REGRESSION
```

The pass rate is the same, but another case fails. A case that got worse is therefore always a regression, whatever else improved.

| Exit code of `compare` | Meaning |
| --- | --- |
| 0 | No regression, and everything the baseline knows was compared |
| 1 | A metric or a case is worse |
| 2 | Wrong option, no such evaluation, or an unreadable database |
| 3 | No regression was found, but not everything could be compared |

## Verdicts

| Verdict | Meaning |
| --- | --- |
| `improvement`, `regression` | The difference exceeds the tolerance |
| `no_significant_change` | It does not |
| `changed` | It exceeds the tolerance, but neither direction is better, as for the number of tool calls |
| `incomparable` | The values do not tell |

"Significant" means larger than the tolerance. It is not a statistical statement: with an agent that is not deterministic, a single run per case can differ by chance. Repeat a case under several IDs if this matters.

Each metric covers the cases that have a value on both sides. If values of the baseline are missing now, the rest can still show a regression, but an improvement or an unchanged value is `incomparable`, because the missing cases may be the bad ones.

| Metric | Computed from | Better |
| --- | --- | --- |
| `pass_rate` | Share of passed cases, among those that passed or failed on both sides | higher |
| `duration_seconds` | Mean duration of a run | lower |
| `total_tokens`, `estimated_cost` | Sum over the cases | lower |
| `tool_failure_rate` | Failed tool calls divided by all | lower |
| `tool_calls` | Number of tool calls | neither |
| `EVALUATOR/CRITERION` | Mean score | higher |

A case that passed and now has the status `error` is a regression, because the baseline proves that it can be executed.

A comparison is conclusive only if at least one case passed or failed in both evaluations. Two evaluations of an agent that never starts are not "unchanged".

## Tolerances

| Metric | Default |
| --- | --- |
| `pass_rate`, `tool_failure_rate`, `tool_calls` | None |
| `score` | 0.01 for deterministic scores |
| `model_score` | 0.05 for scores of models |
| `duration_seconds` | 20 % or 0.1 seconds, whichever is larger |
| `total_tokens`, `estimated_cost` | 10 % |

Durations depend on the machine and on the provider. Raise their tolerance if you compare results of different environments. `--tolerance` replaces that of a metric, an evaluator, or one of its criteria, with an absolute or a relative value:

```shell
agentguard --database-url support.sqlite compare main EVALUATION_ID --tolerance duration_seconds=50% --tolerance exact_match=0.5 --json  # exits with 1
```

It is still a regression, because a case fails that passed before.

## Different setups

Results are comparable only if they were measured alike. Every difference is named in `issues`, and what it affects is `incomparable`:

- **Datasets** with different fingerprints are not compared at all. `--common-cases` compares the cases that have the same ID and definition in both.
- **Evaluators** with another version or configuration, including the threshold, are left out, and so are those used on one side only. Cases then have the status that the other evaluators give them.
- **Prices**: costs that were estimated with different prices are not compared.
- **Incomplete** evaluations are compared by the cases they have, but the result is not conclusive.

## In Python

```python
from agentguard.evaluation import (
    SQLiteEvaluationStore,
    Tolerance,
    Tolerances,
    compare_evaluations,
)

with SQLiteEvaluationStore("support.sqlite") as store:
    baseline = store.get_baseline("main")
    current = store.list(limit=1)[0]
    comparison = compare_evaluations(
        baseline,
        store.iter_cases(baseline.info.id),
        current,
        store.iter_cases(current.info.id),
        tolerances=Tolerances(duration_seconds=Tolerance(relative=0.5)),
    )

print(comparison.verdict, comparison.has_regressions, comparison.is_conclusive)
for case in comparison.cases:
    print(case.case_id, case.verdict)
```

```text
regression True True
order-status regression
refund improvement
```

`EvaluationRunner(storage, evaluators, store=store)` stores an evaluation. `create_evaluation_store()` opens the configured database.

## Stored evaluations

```shell
agentguard --database-url support.sqlite list-evaluations --limit 5
agentguard --database-url support.sqlite show-evaluation main
agentguard --database-url support.sqlite show-evaluation main --failures --json
```

Evaluations are in the database of the traces, in tables of their own (`evaluations`, `evaluation_cases`, `evaluation_baselines`). Traces are not changed, and deleting a run does not change a stored result. An evaluation records the dataset, evaluators with their configuration, prices, the versions of AgentGuard and Python, and the `metadata` you give it, such as the version of the agent. It does not record the agent itself.

Only a complete evaluation can be a baseline. Setting a name again moves it. `store.delete` refuses to delete a baseline; remove its name first with `store.delete_baseline`.

Results quote inputs and outputs unless the evaluation was made with `--no-content` or `include_content=False`. The configuration of the evaluators is always stored.

## In CI

Baselines are in a local database file. Keep this file between builds, for example as an artifact of the main branch, or evaluate both versions in the same build. Judges need credentials and cost money; `AGENTGUARD_DISABLE_MODEL_CALLS=1` makes sure that none is called.
