# Troubleshooting

Start with `doctor`. It checks Python, the packages, the integrations, and the database, and changes nothing:

```shell
agentguard doctor
```

Each problem has a line `Fix:`. Add `--imports` if a framework is installed but does not work. The output has local paths, so look at it before you share it.

## Commands

### `agentguard` is not found

The virtual environment is not active. Use `uv run agentguard`, activate the environment, or use `python -m agentguard` with the Python of the environment.

### `No such option: --database-url`

Global options go before the command:

```shell
agentguard --database-url demo.sqlite list-runs
```

For `No such option: --table` and the like, it is the other way round: options of a command go after it.

### Times, dates, and IDs are rejected

- `invalid date`: write ISO 8601, such as `2026-01-31` or `2026-01-31T12:00:00+01:00`.
- `invalid run ID`: write the full ID, at least its first 4 characters, or `latest`.
- `2 runs start with abcd`: add more characters of one of the IDs that are listed.

## Database

### Runs are missing

```text
Note: the database .../agentguard.sqlite does not exist yet
No persisted runs found.
```

The command looks at another database than your agent. `doctor` shows the path and where it comes from: `--database-url`, `AGENTGUARD_DATABASE_URL`, or the default. A relative path depends on the current directory, so use an absolute one if you change directories.

`there is no run yet` and `run not found` can have the same cause. So can missing runs of the demo: they are in `agentguard-demo/demo.sqlite`, not in the default database. See [its results](demo.md#look-at-the-results).

### An evaluation is not found

`there is no evaluation or baseline 'NAME'`, or `there is no evaluation yet`: `agentguard list-evaluations` shows what exists. The command may look at another database, as above.

### `is a database of another program`

`doctor` says `belongs to another program`. The SQLite file has no tables of AgentGuard. Choose another path. Commands that only read do not change the file, but `test` and `evaluate` would add tables to it.

### `failed to open the database`

| Cause | Fix |
| --- | --- |
| The path is a directory | Name a file in it |
| The file is not a SQLite database; `doctor` says `file is not a database` | Choose another file |
| `the database is locked`: another program is writing for a long time | Wait for it, or stop it. AgentGuard tries for some seconds before it gives up |

### `only sqlite database URLs are supported`

Use a path, or a URL that starts with `sqlite:///`.

### `an in-memory database is not shared with your agent`

`test` and `evaluate` need a database in a file. Give a path instead of `:memory:`.

## Integrations

### The framework version is not supported

An adapter raises an error such as `unsupported LangGraph version '0.5.0'; supported version is 0.6.11`, and `doctor` shows `WARN`. Install the version that `doctor` names. The [README](../README.md#framework-integrations) lists all supported versions.

### `not installed (optional)`

This is no error. Install the extra only if you use the framework, for example `uv sync --extra langchain`. `uv sync` removes extras that you do not name, so name all that you need.

## Testing and evaluation

### The target cannot be imported

| Message | Fix |
| --- | --- |
| `the target must be MODULE:NAME` | Write the module and the function, such as `research_assistant:run` |
| `cannot import NAME: ModuleNotFoundError: No module named 'NAME'` | Run the command in the directory of the module, or install the module |
| The same with another name at the end | Your module imports a package that is missing. Install it in the same environment as AgentGuard |
| `module NAME has no FUNCTION` | Correct the name of the function |

### `no run was recorded; the target must pass run_id to its adapter`

- The target did not pass its argument `run_id` on. See [targets](testing.md#targets).
- The agent wrote to another database. Call `create_storage_backend()` without arguments in the target, so that it uses the database of the command.

If the message starts with `the target raised`, your code failed before the run started. The next line has its error.

### `--concurrency and --timeout need an asynchronous target`

Define the target with `async def`, or leave the options out.

### `compare` finds nothing although the agent changed

`latest` is the evaluation that started last. If `evaluate` failed before it started, `latest` is still the one before. Look at the two IDs at the top of the output. If they are the same, `compare` also prints a note.

### `compare` exits with 3

Something could not be compared. The output says why, in lines that start with `Note:` or contain `incomparable`. A common cause is that `evaluate` was interrupted, which `list-evaluations` shows as `incomplete`. See [different setups](regression-testing.md#different-setups).

## Cost

| `metrics` shows | Cause and fix |
| --- | --- |
| `Estimated cost: unavailable (no pricing given)` | AgentGuard has no prices of its own. Add `--pricing FILE` with [your prices](metrics.md#estimated-cost) |
| `unavailable (no_price_for_model x1)` | The file has no price for this model. Use the name and provider that `metrics` shows under `Model calls` |
| `unavailable (no model calls recorded)` | The trace has no model calls. Not every integration [records them](tracing.md#what-each-integration-records) |
| `Reported cost: unavailable` | The framework did not report a cost. This is normal |

An evaluation shows `Estimated agent cost: unknown` if `evaluate` had no `--pricing`.

## Demo

### `has other files; choose another directory with --output`

The demo writes only to a new or empty directory, or to that of an earlier demo. Choose one: `agentguard demo --output DIRECTORY`. `--reset` does not help, because it deletes only files of the demo.

### The demo refuses `--database-url`

It never writes to your database. Use `agentguard demo --output DIRECTORY` to choose where its own database is.

### The demo shows more runs each time

It adds to the database of the last demo. `agentguard demo --reset` starts again. This also deletes what you recorded in that database.
