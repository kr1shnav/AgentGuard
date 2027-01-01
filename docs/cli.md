# CLI Reference

`agentguard` inspects recorded runs, tests agents, and compares evaluations. `agentguard COMMAND --help` lists the options of a command with examples. For a first look, run [`agentguard demo`](#demo), or follow the [quickstart](quickstart.md).

```text
agentguard [GLOBAL OPTIONS] COMMAND [ARGUMENTS] [OPTIONS]
```

In a checkout of this repository, put `uv run` in front, or activate the virtual environment. `python -m agentguard` is the same program.

## Global options

| Option | Meaning |
| --- | --- |
| `--database-url PATH` | The database; see [below](#database) |
| `--version` | Print the version |
| `--install-completion`, `--show-completion` | Install or print the completion for your shell |
| `--help`, `-h` | Show the help. Every command has this option too |

**Global options go before the command.** All other options go after it:

```shell
agentguard --database-url demo.sqlite list-runs --table
```

## Database

The first of these that is set selects the database:

1. `--database-url`
2. The environment variable `AGENTGUARD_DATABASE_URL`
3. `~/.agentguard/agentguard.sqlite`

The value is a path or a SQLite URL such as `sqlite:///demo.sqlite`. A relative path starts at the current directory. Other databases are not supported.

`test` and `evaluate` create a missing database, with its directory, because they record runs. `demo` uses a database of its own and refuses `--database-url`. All other commands only print a note to standard error and behave as if the database were empty.

`~` at the start is your home directory.

The database must belong to AgentGuard. Commands that only read refuse another SQLite file. `test` and `evaluate` would add tables to it, so check a path that you are not sure about with `doctor`.

## Naming runs and evaluations

| You can write | For a run | For an evaluation |
| --- | --- | --- |
| The full ID | yes | yes |
| Its first characters, at least 4 | yes | yes |
| `latest`, the one that started last | yes | yes |
| The name of a baseline, such as `main` | no | yes |

If several IDs start with the same characters, the command lists them and exits with 2. A baseline name takes precedence over the start of an ID. `latest` always means the last evaluation, so it cannot be the name of a baseline. `--run` and `--runs` of `test` and `evaluate` need full IDs.

## Runs

### `list-runs`

Lists runs. Without options it prints all of them in the order of their IDs, and with any option one page, newest first.

```shell
agentguard list-runs --table --status failed --limit 20
```

| Option | Meaning |
| --- | --- |
| [Filters](#filters) | Select runs |
| `--sort FIELD` | `started_at` (default), `duration`, `agent_name`, or `status` |
| `--ascending` | Lowest first |
| `--limit N`, `--offset N` | Size of the page, 50 by default and at most 1000, and the runs to skip |
| `--table` | A table with short IDs and durations. Not with `--json` |
| `--json` | [JSON](#json-output) |

### Filters

`list-runs` and `run-stats` have the same filters. A run must match all of them: `--status`, `--framework`, `--agent`, `--agent-contains`, `--since`, `--until`, `--min-duration`, `--max-duration`, `--failures` or `--no-failures`, `--tool`, `--model`, and `--metadata`. [Finding runs](querying.md#command-line) explains them.

### `run-stats`

Counts runs, and shows their success rate and durations. Cancelled and unfinished runs do not count for the success rate.

```shell
agentguard run-stats --by framework
```

| Option | Meaning |
| --- | --- |
| [Filters](#filters) | Select runs |
| `--by framework`, `--by day` | Also list each framework, or each day in UTC |
| `--json` | [JSON](#json-output), always with frameworks and days |

### `show-run`

Shows the stored fields of a run, and the evaluations that used it.

```shell
agentguard show-run latest
```

`--json` prints [JSON](#json-output).

### `inspect-run`

Shows the spans of a run as a tree, its figures, and its failures. See [traces](tracing.md#inspecting-a-run).

```shell
agentguard inspect-run latest --failures
```

| Option | Meaning |
| --- | --- |
| `--failures` | Only failed and unfinished spans, and those around them |
| `--depth N` | Levels of the tree; 1 shows the outermost spans only |
| `--max-spans N` | Print at most this many spans, failures, and inconsistencies |
| `--all` | No limit, also in a [terminal](#terminals-pipes-and-files) |
| `--json` | The same document as `export --no-events`. Not with `--failures`, `--depth`, or `--max-spans` |

### `show-trace`

Lists the stored events of a run.

```shell
agentguard show-trace latest --type tool_failed
```

| Option | Meaning |
| --- | --- |
| `--type TYPE` | Only events of this type; repeatable |
| `--limit N` | Print at most this many events |
| `--after SEQUENCE` | Continue after this sequence number. The output tells it if more events follow |
| `--all` | No limit, also in a [terminal](#terminals-pipes-and-files) |
| `--json` | [JSON](#json-output) with the payloads: prompts, answers, and tool data |

### `metrics`

Shows durations, tokens, calls, and cost of a run. See [metrics](metrics.md).

```shell
agentguard metrics latest --pricing pricing.json
```

`--pricing FILE` supplies [your prices](metrics.md#estimated-cost), without which the cost is not estimated. `--json` prints [JSON](#json-output).

### `export`

Writes a run with everything derived from it. See [export](export.md).

```shell
agentguard export latest --output run.json --no-content
```

| Option | Meaning |
| --- | --- |
| `--output FILE`, `-o` | Write to this file instead of standard output |
| `--force` | Replace an existing file |
| `--format json`, `--format jsonl` | One document (default), or one record per line |
| `--events`, `--no-events` | With (default) or without the events |
| `--content`, `--no-content` | With (default) or without prompts, answers, tool data, and messages |
| `--pricing FILE` | Estimate the cost |

## Testing and evaluation

`test` and `evaluate` import your code from the current directory and run it.

### `test`

Checks an agent, or recorded runs, against the cases of a suite or dataset. Results are not stored, but the runs are. See [testing](testing.md).

```shell
agentguard test suite.json --target research_assistant:run
```

| Option | Meaning |
| --- | --- |
| `--target MODULE:FUNCTION` | The [function](testing.md#targets) that runs your agent |
| `--run CASE=RUN_ID`, `--runs FILE` | Check [recorded runs](testing.md#recorded-runs) instead |
| `--case ID`, `--tag TAG` | Only these cases; repeatable |
| `--functions MODULE:NAME` | Functions for [custom assertions](testing.md#assertions) |
| `--pricing FILE` | Prices, which `max_cost` needs |
| `--concurrency N`, `--timeout SECONDS` | Cases at once, and the time for each. Both need an asynchronous target |
| `--content`, `--no-content` | With (default) or without the expected and actual values |
| `--json` | [JSON](#json-output) |

### `evaluate`

Checks and scores the cases, and stores the result. It exits with 0 when it has finished, even if cases failed.

```shell
agentguard evaluate suite.json --target research_assistant:run --evaluators evaluators.json --pricing pricing.json
```

It has `--target`, `--run`, `--runs`, `--functions`, `--pricing`, `--concurrency`, `--timeout`, `--content`, `--no-content`, and `--json` of `test`, but always uses all cases. Its other options are:

| Option | Meaning |
| --- | --- |
| `--evaluators FILE` | File with [built-in evaluators](evaluators.md) |
| `--evaluator MODULE:NAME` | An evaluator in Python, such as a [model judge](evaluators.md#model-judges); repeatable |
| `--allow-model-calls` | Let model judges call their model. This can cost money |
| `--name NAME` | Name of the evaluation; by default that of the dataset |
| `--metadata KEY=VALUE` | Describe the agent, for example its version; repeatable |

### `set-baseline`

Gives an evaluation a name, or moves the name to it. Only a complete evaluation can be a baseline.

```shell
agentguard set-baseline main latest
```

`--json` prints [JSON](#json-output).

### `compare`

Compares an evaluation with an earlier one: first the baseline, then the current one. See [regression testing](regression-testing.md).

```shell
agentguard compare main latest  # 0, 1, or 3: see the exit codes
```

| Option | Meaning |
| --- | --- |
| `--tolerance METRIC=VALUE` | Allowed [deviation](regression-testing.md#tolerances), such as `0.05` or `10%`; repeatable |
| `--common-cases` | Compare different datasets by the cases that they share |
| `--output FILE`, `-o` | Also write the JSON document to this file. An existing file is refused |
| `--force` | Replace the file of `--output` |
| `--json` | [JSON](#json-output) |

### `list-evaluations`

Lists stored evaluations, newest first, with their baseline names.

```shell
agentguard list-evaluations --limit 5
```

`--name NAME` selects evaluations with exactly this name. `--limit N` (50 by default, at most 1000) and `--offset N` select a page. `--json` prints [JSON](#json-output).

### `show-evaluation`

Shows an evaluation with its cases and scores.

```shell
agentguard show-evaluation main
```

`--failures` lists only the cases that did not pass. `--json` prints [JSON](#json-output). `--output FILE` or `-o` also writes the JSON document to a file, and `--force` replaces an existing one.

## Setup

### `demo`

Records a scripted agent, evaluates it and a worse version, and compares them. It needs no API key and no network. The [demo guide](../examples/demo/README.md) describes what it shows.

```shell
agentguard demo
```

| Option | Meaning |
| --- | --- |
| `--output DIRECTORY` | Where to write; `agentguard-demo` by default. A directory with other files is refused |
| `--reset` | Delete the files of an earlier demo first. Without it, the demo adds to its database |
| `--json` | [JSON](#json-output) |

### `doctor`

Checks Python, the packages, the integrations, whether model judges are disabled, and the database. It changes nothing and shows no credentials, but it prints local paths.

```shell
agentguard doctor
```

`--imports` also imports the installed frameworks, which takes longer. `--json` prints [JSON](#json-output).

`FAIL` must be fixed, and only it changes the exit code. `WARN` can cause problems. `INFO` is for your information, such as an optional package that is missing.

## JSON output

`--json` prints one document to standard output. Notes and errors go to standard error, and so does what your agent prints from Python. If a command fails before it has a result, standard output is empty. Check the exit code first.

| Command | Document |
| --- | --- |
| `list-runs` | `runs`, `total`, `limit`, `offset`, `has_more` |
| `run-stats` | `total`, `by_status`, `duration`, `success_rate`, and the lists `frameworks` and `days` |
| `show-run` | The fields of the run, and the list `evaluations` |
| `show-trace` | `run_id`, `events`, `has_more` |
| `inspect-run`, `export` | The [export schema](export.md#schema), which has a version |
| `metrics` | The fields of [`RunMetrics`](metrics.md#fields) |
| `test` | `suite`, `summary`, `cases` |
| `evaluate`, `show-evaluation` | `info`, `summary`, `finished_at`, `is_complete`, `cases` |
| `list-evaluations` | A list of such documents without `cases`, but with `baselines` |
| `compare` | `baseline`, `current`, `compared_cases`, `issues`, `metrics`, `cases`, `has_regressions`, `is_conclusive`, `verdict` |
| `set-baseline` | `baseline`, `evaluation_id` |
| `demo` | `ok`, `problems`, `database`, `export`, `runs`, `evaluations`, `baseline`, `comparison` |
| `doctor` | `ok`, `version`, `database` with `path` and `source`, and `checks` with `id`, `status`, `message`, `fix` |

Unknown values are `null`. Only the export has a version of its own, so prefer it for data that you keep.

## Terminals, pipes, and files

In a terminal, `show-trace` prints at most 100 events, and `inspect-run` at most 200 spans, failures, and inconsistencies. Both tell what is missing. In a pipe or a file they print everything, unless you give a limit. `--json` is never shortened by default.

Other commands print the same in both cases. `list-runs` without options and `export` without `--output` can therefore be long in a terminal too.

Stored text is printed on one line, and control characters are replaced. Only JSON and exports have the original text.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | The command did its work. For `test`, all cases passed. For `compare`, there is no regression and everything was compared |
| 1 | `test`: not every case passed. `compare`: a regression. `doctor`: a check failed. Others: the database or the output file cannot be used |
| 2 | A wrong option, argument, or definition file, code that cannot be imported, or an unknown run or evaluation. For `compare`, also a database that cannot be used |
| 3 | `compare` only: no regression was found, but not everything could be compared |
| 130 | Stopped with Ctrl+C |

Some codes need care:

- `test` also exits with 1 if the database cannot be opened. With `--json`, standard output is then empty.
- `evaluate` exits with 0 even if every case failed. Use `test` or `compare` to fail a build.
- `list-runs`, `list-evaluations`, and `run-stats` exit with 0 if the database does not exist. `doctor` does too.
- `set-baseline` exits with 1, not 2, if the evaluation is incomplete.
- `demo` exits with 0 although a run fails and a version is worse, because both are intended. It exits with 1 if anything else goes wrong.
- `agentguard` without a command prints the help and exits with 2.
- A command whose output is closed early, for example by `head`, exits with 1.

## Scripts and CI

- Set `AGENTGUARD_DATABASE_URL` once for all commands.
- Stop if `evaluate` fails. Otherwise `latest` is still the previous evaluation. If that is the baseline, `compare main latest` compares it with itself and exits with 0, with a note on standard error.
- Treat code 3 of `compare` as a failure, unless you accept an incomplete comparison.
- Use `--output FILE` of `export`, `compare`, and `show-evaluation` rather than `>`. The file is complete or not written at all, and its encoding does not depend on the shell.
- `AGENTGUARD_DISABLE_MODEL_CALLS=1` makes sure that no [judge](evaluators.md#model-judges) calls a model.

In a POSIX shell, with a baseline `main` in the database:

```bash
set -e
agentguard evaluate suite.json --target research_assistant:run --evaluators evaluators.json --pricing pricing.json
agentguard compare main latest
```

How to keep the baseline between builds is described in [regression testing](regression-testing.md#in-ci). The script `check_regression.py` of the [demo](../examples/demo/README.md#finding-a-regression) evaluates both versions in one build instead.
