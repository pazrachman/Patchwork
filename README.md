<div align="center">

# 🟧🟦🟩 Patchwork

**A terminal coding agent that edits your code in small, safe patches and proves the change works.**

Patchwork is a coding harness, built from scratch in Python: the code that sits between a language model and your project.
The model asks to read, search, edit and test. Patchwork checks every request, runs it, and sends the result back.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![OpenRouter](https://img.shields.io/badge/models-OpenRouter-6E56CF)
![Docker](https://img.shields.io/badge/tests-Docker%20sandbox-2496ED)
![Tests](https://img.shields.io/badge/pytest-290%2B%20tests-brightgreen)

</div>

---

## Why Patchwork

Most of what makes a coding agent useful is not the model, it is the harness around it.
Patchwork is that harness, written without an agent framework:

- **The model never touches your disk.** Every file read, search, edit and test run goes through a tool that Patchwork validates and executes.
- **Edits are unified diffs, not file rewrites.** Each patch is checked against the exact version the model read, and applied all-or-nothing.
- **Changes are verified.** After every edit Patchwork runs your unit tests in an isolated Docker container and feeds failures back to the model until they pass.
- **You stay in control of cost.** Budget Guard estimates the price of every model call *before* it is sent and stops the run if it would cross your limit.

## How it works

```mermaid
flowchart LR
    U[You: a request in plain English] --> A[Agent loop]
    A -->|messages + tool list| M[(Model via OpenRouter)]
    M -->|tool call + id| A
    A --> G{Checks}
    G -->|inside workspace?<br/>read before edit?<br/>tests protected?<br/>within budget?| T[Tools]
    T --> F[list_files · read_file · read_lines]
    T --> S[search · semantic_search]
    T --> D[apply_diff]
    T --> R[run_tests]
    D -->|after every edit| R
    R --> X[[Docker sandbox<br/>no network · no secrets]]
    T -->|result + same id| A
    A -->|done / call limit / budget| O[Verified · Tests failing · Unverified]
    A -.trace.-> P[(Respan)]
```

## Features

| | Feature | Details |
|---|---|---|
| 🧰 | **Native tool calling** | `list_files`, `read_file`, `read_lines`, `search`, `semantic_search`, `apply_diff`, `run_tests`. Every result goes back with the matching call ID. |
| 🩹 | **Safe diff edits** | SHA-256 stale-file check, `git apply --check`, a content-match fallback for slightly malformed hunks, and all-or-nothing application. Rename, copy, mode-change and binary patches are refused. |
| 🧪 | **Test-and-repair loop** | The full suite runs after every edit. Failing test names and messages go back to the model. Test files and pytest config files are protected from edits. |
| 📦 | **Docker sandbox** | Generated code runs with `--network none`, no environment variables, dropped capabilities, a non-root user, a memory limit and a timeout, on a throwaway copy of the workspace. |
| 🔍 | **Text + semantic search** | ripgrep (with a Python fallback) for exact names, and a local embedding index (fastembed + `bge-small-en-v1.5`) over `ast` functions and classes for questions in plain English. The index refreshes only changed files. |
| 💰 | **Budget Guard** | A spending limit per session, checked before each call using OpenRouter's live prices, a warning at 80%, and a local ledger with `/budget` totals per day and per model. |
| 🔁 | **Model choice** | `/model` switches models mid-session. Patchwork checks that the model exists and supports tools before using it. |
| 📈 | **Observability** | Every agent run is a Respan trace with each model call and tool call as a span. Local logs go to `.patchwork/patchwork.log`. API keys never appear in either. |
| 🎨 | **Terminal UI** | Built with `rich`: live tool steps, highlighted diff panels, a Result panel and a status line with calls, tests and budget. |

## Quick start

**Requirements:** Python 3.11+, Git, Docker (for running tests) and an [OpenRouter](https://openrouter.ai) API key.

```bash
git clone https://github.com/pazrachman/Patchwork.git
cd Patchwork
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # then fill in your keys
pytest -q
```

`.env`:

```bash
OPENROUTER_API_KEY=           # required
PATCHWORK_MODEL=              # default model, e.g. a tool-capable model from openrouter.ai/models
RESPAN_API_KEY=               # optional: leave empty to turn tracing off
```

Start a session in the demo workspace:

```bash
patchwork run --max-calls 8 --budget 0.05
```

```
patchwork [deepseek/deepseek-v4.1-flash-1017]> Run the unit tests first, then fix the bug that makes them fail.
```

## Commands

| Command | What it does |
|---|---|
| `patchwork run` | Interactive session. Options: `--model`, `--edit-mode agent\|diff\|whole`, `--max-calls`, `--test-timeout`, `--budget`, `--yes`, `--plain`, `-w <workspace>` |
| `patchwork apply <file.patch>` | Apply a hand-written diff through the same safety checks |
| `patchwork compare "<request>" -f <file> -t "<test>" --expect <text>` | The same change as a whole-file reply and as a diff, side by side |
| `patchwork semantic "<question>"` | Search the code by meaning |
| `patchwork lookup-eval lookup_questions.json` | grep versus semantic search on questions with answers marked in advance |
| `patchwork compare-models --revision <tag> --request-file request.txt --models <A> <B> --acceptance acceptance/` | Run two models from the same clean revision and score them on a hidden acceptance test |
| `patchwork budget` | Spending today, in the last 7 days and per model |
| `patchwork -v ...` | Also print log messages to the terminal |

Inside a session: `/model <id>`, `/budget`, `exit`.

## Experiments

All numbers are from real runs on the demo project, an API cost calculator that Patchwork grew from one file into three modules.

**Whole file versus diff** (same change, same model)

| Mode | Output tokens | of which reasoning | Time | Cost |
|---|---|---|---|---|
| Whole file | 1,279 | 257 | 4.8 s | $0.00108 |
| Diff | 9,322 | 8,553 | 15.4 s | $0.00690 |

The diff text itself was about 25% smaller, but the model spent about 33 times more reasoning tokens building it. On a small file, the whole-file reply was cheaper.

**grep versus semantic search** (4 questions, answers marked in advance)

| Method | Hits in top 3 | Average lookup |
|---|---|---|
| grep | 3 / 4 | 0.26 ms |
| Semantic search | 4 / 4 | 3.87 ms |

**Two models, one request, a hidden acceptance test**

| Model | Visible tests | Acceptance | Model calls | Cost |
|---|---|---|---|---|
| `deepseek/deepseek-v4.1-flash-1017` | 7 / 7 | ✅ PASS | 5 | $0.00179 |
| `google/gemma-4-26b-a4b-it` | 7 / 7 | ❌ FAIL | 1 | $0.00015 |

Both versions passed the visible tests, because the smaller model answered without calling any tool and changed nothing. Only the acceptance test, which the model never saw, caught it.

## Project layout

```
Patchwork/
├── harness/patchwork/     # the harness: CLI, agent loop, tools, patching, sandbox, search, budget, tracing
├── harness/tests/         # unit tests for the harness (no network needed)
├── demo/                  # the workspace: the only folder the model can read or change
├── acceptance/            # hidden acceptance test, outside the workspace
├── lookup_questions.json  # grep vs semantic search questions
└── request.txt            # the multi-file request used for the model comparison
```

## Security notes

- The model's file access is limited to the workspace. `.env*`, `.git`, virtual environments, caches and generated files are invisible to every tool.
- Patchwork asks Git which files a patch would touch and refuses anything the plain headers don't name.
- Tests run without network access or secrets. The harness itself needs the network only to call OpenRouter.
- API keys are read from the environment and are never logged, traced or sent into the sandbox.

---

