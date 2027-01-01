# Source of the demo

This is the agent that `agentguard demo` runs. The [demo guide](../../docs/demo.md) explains what it shows, what is real, and what is scripted. The [quickstart](../../docs/quickstart.md) is a guided tour.

In a clone, put `uv run` in front of the commands below, or activate the virtual environment.

## Files

| File | Content |
| --- | --- |
| `research_assistant.py` | Tools, scripted model, agent loop, and the targets `run` and `run_v2` |
| `recording.py` | Records an agent loop with AgentGuard. Start here to integrate your own |
| `run_demo.py` | The scenarios. Started as a script, it records only them, without the evaluations |
| `check_regression.py` | Compares two versions of the agent, for example in CI |
| `documents` | The texts that the tools search and read |
| `suite.json` | Test cases, one of which expects a failed run |
| `evaluators.json`, `pricing.json` | Scores and prices for `agentguard evaluate` |

`python run_demo.py --output DIRECTORY` runs the scenarios from your copy of the source. Unlike `agentguard demo`, it replaces the database of an earlier demo in this directory.

## Testing your changes

Run these commands in this directory. They create `demo.sqlite` here:

```shell
agentguard --database-url demo.sqlite test suite.json --target research_assistant:run
agentguard --database-url demo.sqlite test suite.json --target research_assistant:run_v2  # exits with 1
```

To evaluate and compare the two versions, follow the [quickstart](../../docs/quickstart.md#find-a-regression).

## Finding a regression

In CI, one script can evaluate both versions through the Python interface, without a database that you keep between builds:

```shell
python examples/demo/check_regression.py                  # exits with 1, because run_v2 is worse
python examples/demo/check_regression.py --candidate run  # exits with 0
```

Run it in the directory of the repository. It writes `regression.sqlite` and the report `regression.json`, which has the fields of `compare --json`, to `agentguard-regression` or the directory given with `--output`. Its exit codes are those of [`compare`](../../docs/cli.md#exit-codes). To use it in your project, replace the targets and the three JSON files.
