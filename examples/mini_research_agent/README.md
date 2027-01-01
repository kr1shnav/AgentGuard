# Mini research agent

A small research assistant that uses Google's Gemini through LangChain. It searches a local knowledge base, reads documents, calculates, and names its sources. AgentGuard records every question as a run, and evaluates the agent.

Unlike the [demo](../demo/README.md), this example calls a real model. It needs an API key and the network, and there is no scripted replacement: without a key it stops with an error. Only the automated tests use scripted answers.

## Quick start

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/), and a key from [Google AI Studio](https://aistudio.google.com/apikey).

Windows PowerShell, in the directory of the repository:

```powershell
uv sync --extra gemini
cd examples\mini_research_agent
Copy-Item .env.example .env
notepad .env
uv run python -m src.cli ask "When did Voyager 1 cross the heliopause?"
```

Windows CMD:

```bat
uv sync --extra gemini
cd examples\mini_research_agent
copy .env.example .env
notepad .env
uv run python -m src.cli ask "When did Voyager 1 cross the heliopause?"
```

In `.env`, write your key after `GOOGLE_API_KEY=`.

`uv sync` removes packages of extras that you do not name. To keep the development environment, add `--extra gemini` to the command in [CONTRIBUTING](../../CONTRIBUTING.md#development-setup).

## Configuration

| Variable | Meaning |
| --- | --- |
| `GOOGLE_API_KEY` | Required. Key of the Gemini Developer API, not of Vertex AI |
| `GEMINI_MODEL` | Optional; `gemini-3.5-flash-lite` by default. It must support function calling |
| `AGENTGUARD_DATABASE_URL` | Optional. Database of the runs; `~/.agentguard/agentguard.sqlite` by default |

The first two can be in `.env` or in the environment, which wins. To set a variable for the current window only:

```powershell
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
$env:AGENTGUARD_DATABASE_URL = "$PWD\research.sqlite"
```

```bat
set "GEMINI_MODEL=gemini-3.5-flash-lite"
set "AGENTGUARD_DATABASE_URL=%CD%\research.sqlite"
```

`AGENTGUARD_DATABASE_URL` is not read from `.env`, because the command `agentguard` would not see it there and would look into another database.

The default model was chosen on 2027-01-01: Google lists it as [stable, with function calling](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) and has a free tier for it. Look at the [deprecations](https://ai.google.dev/gemini-api/docs/deprecations) if it is no longer available.

## Commands

Run them in this directory, in CMD or PowerShell:

```shell
uv run python -m src.cli ask "How much of the energy of wind can a turbine capture?"
uv run python -m src.cli ask "What is 16 / 27 in percent?" --pricing data/pricing.json
uv run python -m src.cli ask "Read astro-001 and summarize it" --no-content
uv run python -m src.cli chat
uv run python -m src.cli evaluate
uv run python -m src.cli evaluate --config no-retrieval
uv run python -m src.cli check-regression
```

Every answer is followed by the cited documents, the run ID, and the tokens. In `chat`, each question is answered on its own, without the earlier ones, and is a run of its own. Enter `exit` to leave.

| Exit code | Meaning |
| --- | --- |
| 0 | Answered; all cases passed; no regression |
| 1 | No answer; a case did not pass; a regression |
| 2 | Wrong option or configuration, or Gemini could not be called during an evaluation |
| 3 | No regression was found, but not everything could be compared |

## Looking at the recorded runs

```shell
uv run agentguard list-runs --table
uv run agentguard list-runs --failures
uv run agentguard inspect-run RUN_ID
uv run agentguard inspect-run RUN_ID --failures
uv run agentguard metrics RUN_ID
uv run agentguard metrics RUN_ID --pricing data/pricing.json
uv run agentguard show-trace RUN_ID
uv run agentguard export RUN_ID --output trace.json
```

`RUN_ID` is an ID, its first characters, or `latest`. `inspect-run` shows model calls, tool calls, their durations, and failures. The inputs and outputs of the tools are in the export. See the [CLI reference](../../docs/cli.md).

A tool error that the model can solve, such as an unknown document ID, is recorded as a failure and marked as recovered if the run completed. If Gemini cannot be called, a tool crashes, or there is no answer after 8 model calls, the run is failed.

## Evaluation

[`data/evaluation_dataset.json`](data/evaluation_dataset.json) has five cases: a fact to search, a document to read, a calculation, a question without an answer in the documents, and a document that does not exist. The checks are deterministic; no model judges the answers.

`check-regression` runs them with two versions of the agent. The second, `no-retrieval`, is worse on purpose: it cannot search or read and is told to answer from memory. The command stores the first evaluation as the baseline `mini-research-agent` and should end with a regression and exit code 1. To look at the stored results again:

```shell
uv run agentguard list-evaluations
uv run agentguard show-evaluation EVALUATION_ID --failures
uv run agentguard compare mini-research-agent EVALUATION_ID
```

If a call of Gemini fails, the evaluation stops and stays incomplete, because a used-up quota says nothing about the agent.

Gemini is not deterministic. A case can fail once and pass the next time, and the checks look for fixed wording such as "could not find". Look at the trace before you blame a change.

## Tokens and cost

Tokens are those that Gemini reports; output includes thinking. If it reports none, they are shown as `unavailable`, not as 0. If it reports only some counts of a call, `langchain-google-genai` fills in 0 for the others, which AgentGuard cannot tell from a real 0.

No cost is shown unless you pass `--pricing`. [`data/pricing.json`](data/pricing.json) has the prices of the default model in the paid standard tier, copied from [Google's price list](https://ai.google.dev/gemini-api/docs/pricing) on 2027-01-01. Check them before you rely on them, and add your model if you use another one. The result is an estimate, not an invoice: it does not know the free tier, discounts, or requests that the client repeated.

## Architecture

```text
question -> ResearchAgent -> Gemini -> tool calls -> tools -> Gemini -> ... -> answer + sources
                  |
      LangChainAdapter.observe -> TracingService -> SQLite -> agentguard CLI, evaluation
```

| File | Content |
| --- | --- |
| `src/config.py` | Settings from the environment and `.env` |
| `src/knowledge_base.py` | Documents, and a TF-IDF search without a model |
| `src/tools.py` | `search_knowledge_base`, `read_document`, and `calculator` |
| `src/agent.py` | The model, the loop, and the recording. Start here |
| `src/evaluation.py` | Evaluation, and the version that is worse on purpose |
| `src/cli.py` | The commands |
| `data/` | Documents, dataset, evaluators, and prices |

- The loop uses `bind_tools` and tool messages of `langchain-core`. `langchain.agents.create_agent` needs `langgraph>=1`, which cannot be installed together with the extra `langgraph` of this repository.
- The list of sources is made by the application, not by the model. It has only documents that a tool returned and that the answer cites.
- The calculator parses the expression and accepts numbers and operators only. It never executes code, and it limits the size of numbers.
- The documents are short notes that were written for this example. Each one links to a page about its subject.

## Security and privacy

- Questions, instructions, and results of tools are sent to Google. In the free tier, Google [uses them to improve its products](https://ai.google.dev/gemini-api/docs/pricing); do not enter confidential data.
- Git ignores `.env`. Never commit it, and delete a key in AI Studio if it was published. The key is not copied into the environment and not stored in traces.
- Traces contain questions, answers, tool data, and error messages in plain text. With `--no-content` they do not. A key or a password that you write into a question is stored like any other text.
- An evaluation always stores its content, because the checks need it.
- LangChain sends traces to LangSmith if you enabled that with its own variables, such as `LANGSMITH_TRACING`. This example does not.
- Text of documents can contain instructions to the model. The tools only read and calculate, so they can do little harm. Keep this in mind if you add other tools.

## Tests

In the directory of the repository. They call no model and need no key; a local server stands in for Gemini:

```shell
uv run python -m pytest examples/mini_research_agent
```

One additional test asks the real Gemini a question. It is skipped unless you enable it and have a key:

```powershell
$env:AGENTGUARD_GEMINI_SMOKE_TEST = "1"
uv run python -m pytest examples/mini_research_agent/tests/test_gemini_smoke.py -rs
```

```bat
set "AGENTGUARD_GEMINI_SMOKE_TEST=1"
uv run python -m pytest examples/mini_research_agent/tests/test_gemini_smoke.py -rs
```

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `GOOGLE_API_KEY is not set` | Add the key to `.env` in this directory, or set the variable |
| `Gemini refused the API key` | Create a new key. A key of Vertex AI or of another Google service does not work |
| `This model is not available` | Set `GEMINI_MODEL` to a model of the [list](https://ai.google.dev/gemini-api/docs/models) |
| `The quota or the rate limit ... is exhausted` | Wait, or look at your limits in AI Studio. In one check, an evaluation needed 12 model calls, and `check-regression` 19 |
| `No module named 'src.cli'` | Change to `examples\mini_research_agent` first |
| `No module named 'langchain_google_genai'` | Run `uv sync --extra gemini` |
| `agentguard` does not find the run | Set the same `AGENTGUARD_DATABASE_URL` in both windows |
| `No answer after 8 calls of the model` | Look at the tool calls with `agentguard inspect-run RUN_ID` and ask a more precise question |
