# inspect-ops-mcp

<!-- mcp-name: io.github.balajeekalyan/inspect-ops-mcp -->

An MCP server that lets a research agent, or a researcher working in Claude, **launch, monitor, compare and debug [Inspect AI](https://inspect.aisi.org.uk/) evals** through typed, auditable tools. You no longer have to drive `inspect eval` through a shell and babysit it.

It wraps Inspect only (this is the MVP). Harbor support is planned for v2.

![Claude comparing two Inspect runs with a baseline and checking whether 60 samples are enough](https://raw.githubusercontent.com/balajeekalyan/inspect-ops-mcp/main/docs/demo.gif)

*Three real runs of a 60-question arithmetic eval. One candidate's output was deliberately capped at 384 tokens to cause a regression; the other's prompt asks for only the final number. Waiting time is cut.*

[![inspect-ops-mcp MCP server – quality and maintenance score on Glama](https://glama.ai/mcp/servers/balajeekalyan/inspect-ops-mcp/badges/score.svg)](https://glama.ai/mcp/servers/balajeekalyan/inspect-ops-mcp)

[![M8ven Score](https://m8ven.ai/badge/mcp/balajeekalyan/inspect-ops-mcp)](https://m8ven.ai/mcp/balajeekalyan/inspect-ops-mcp?s=readme)

[![Inspect Ops MCP server](https://mcprush.com/badge/inspect-ops-mcp/card.svg)](https://mcprush.com/to/inspect-ops-mcp?ref=badge)

## Try it on your existing logs

Already have Inspect logs? You can compare and debug them without launching anything: no API key, no model calls from the server, no changes to your evals environment. You need [uv](https://docs.astral.sh/uv/) and Claude Code.

```bash
uvx inspect-ops-mcp --help   # downloads the packages first, so Claude Code does not time out connecting

claude mcp add inspect-ops \
  -e INSPECT_OPS_LOG_PATHS=/path/to/your/logs \
  -- uvx inspect-ops-mcp
```

Start `claude` and ask about two runs of the same task:

> Compare `/path/to/your/logs/baseline.eval` with `/path/to/your/logs/candidate.eval`. Did the score really drop, or is it noise? Show me the transcript of the worst regression and explain what went wrong.

Claude gets the paired per-sample difference with a confidence interval and p-value, the samples both runs got wrong or that flipped, and the full transcript of any sample you want to look at. What it reads, including transcripts, goes to Claude as part of your conversation.

To launch evals as well, follow [Install](#install) and [Connect](#connect).

## Tools

| Tool | What it does |
|---|---|
| `list_tasks(filter?)` | Lists the tasks in `INSPECT_OPS_TASK_PATHS` and in any registered packages (e.g. `inspect_evals`). |
| `describe_task(task, task_args?)` | Reports the task's sample count, solver, scorer, sandbox, limits and default epochs. |
| `plan_eval(task, model, drop, baseline?, candidate?, epochs?, power?, ...)` | Before a run: how many samples you need to detect a given score drop, what they cost, and the smallest drop the dataset can detect. Launches nothing. |
| `start_eval(task, model, scaffold?, epochs?, limit?, sandbox?, task_args?, model_args?, max_samples?, confirm?)` | Runs a cost gate, then launches `inspect eval` in the background. Returns a task handle. |
| `get_status(run_id)` | Reports status (`working` / `completed` / `failed` / `cancelled`), sample progress and the log path. |
| `list_runs(limit?)` | Lists recent runs, newest first. |
| `cancel_eval(run_id)` | Interrupts the run (like Ctrl+C) so Inspect can write a `cancelled` log that keeps completed samples. Escalates to SIGTERM, then SIGKILL (on Windows: a forced kill of the process tree). |
| `get_results(run, offset?, limit?, only_errors?, sort_by?)` | Returns metrics, totals, and per-sample scores, tokens and cost (paged). Works on in-progress runs. 🖥 |
| `compare_runs(a, b, score?, confidence?, right_above?, max_ids?, ...)` | Paired per-sample deltas with a confidence interval and an exact p-value; which samples both runs got right, both got wrong, or flipped; per-epoch results; and the biggest regressions and improvements. 🖥 |
| `compare_many(baseline, candidates, score?, ...)` | Compares up to 20 runs with one baseline on the samples they all share, with p-values corrected for the number of runs. Lists samples every run got right, every run got wrong, or that split them. 🖥 |
| `get_sample_transcript(run, sample_id, epoch?)` | Returns messages, tool calls, scores with explanations, errors and limits for one sample. |

`run` / `a` / `b` accept either a run id from `start_eval` **or the path/URI of an existing Inspect log**, so you can compare against old baselines too. Local logs must be under `INSPECT_OPS_HOME`, a task path or `INSPECT_OPS_LOG_PATHS`. `s3://`, `gs://` and `az://` URIs are read with the server's own credentials.

Task and `scaffold` specs that name a file must be inside `INSPECT_OPS_TASK_PATHS`, because loading them runs their code. Registry names such as `inspect_evals/gsm8k` are allowed.

🖥 = bound to an [MCP Apps](https://modelcontextprotocol.io/specification/draft/extensions/apps) dashboard (`ui://inspect-ops/dashboard.html`). Hosts that support Apps render the result as an interactive dashboard; everyone else gets the same data as structured JSON.

## Install

Evals run in the **same Python environment as the server**. Anything your tasks import, and the SDK for your model provider (e.g. `anthropic` or `openai`), must be installed there too. Requires Python 3.11+.

**Option 1: install it alongside your evals (recommended).** In the virtual environment you already use for them:

```bash
pip install inspect-ops-mcp    # or: uv pip install inspect-ops-mcp
```

**Option 2: run it with `uvx`.** This needs no install, but `uvx` uses an isolated environment, so a plain `uvx inspect-ops-mcp` can't see your packages. Add each one with `--with`:

```bash
uvx --with anthropic --with inspect-evals inspect-ops-mcp
```

Use `--with-requirements requirements.txt` for a longer list, or `--with-editable /path/to/project` for a local package.

## Connect

Claude Code:

```bash
# Option 1: installed in your evals environment
claude mcp add inspect-ops \
  -e INSPECT_OPS_TASK_PATHS=/path/to/your/evals \
  -e INSPECT_OPS_MODEL_COSTS=/path/to/model-costs.yaml \
  -- /path/to/venv/bin/inspect-ops-mcp

# Option 2: uvx
claude mcp add inspect-ops \
  -e INSPECT_OPS_TASK_PATHS=/path/to/your/evals \
  -e INSPECT_OPS_MODEL_COSTS=/path/to/model-costs.yaml \
  -- uvx --with anthropic --with inspect-evals inspect-ops-mcp
```

Use the full path to the command, because MCP clients usually start servers without your virtual environment activated. On Windows it is `C:\path\to\venv\Scripts\inspect-ops-mcp.exe` (double the backslashes in JSON).

`INSPECT_OPS_MODEL_COSTS` is optional; see [Configuration](#configuration-environment-variables).

Claude Desktop / other clients:

```json
{
  "mcpServers": {
    "inspect-ops": {
      "command": "/path/to/venv/bin/inspect-ops-mcp",
      "env": {
        "INSPECT_OPS_TASK_PATHS": "/path/to/your/evals",
        "INSPECT_OPS_MODEL_COSTS": "/path/to/model-costs.yaml",
        "ANTHROPIC_API_KEY": "..."
      }
    }
  }
}
```

For `uvx`, set `"command": "uvx"` and `"args": ["--with", "anthropic", "--with", "inspect-evals", "inspect-ops-mcp"]`.

`inspect-ops-mcp --transport streamable-http --port 8765` serves over HTTP instead of stdio.

Model API keys and sandbox setup (Docker, or the Modal and Daytona sandbox plugins) are ordinary Inspect configuration. The server simply runs `inspect eval` with your environment.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `INSPECT_OPS_HOME` | `~/.inspect-ops` | Run records, logs and `audit.jsonl`. |
| `INSPECT_OPS_TASK_PATHS` | cwd | Task directories, separated by `:` (`;` on Windows). The first one is also the working directory for launches. |
| `INSPECT_OPS_TASK_PACKAGES` | — | Comma-separated packages whose registered tasks are listed, e.g. `inspect_evals`. |
| `INSPECT_OPS_MODEL_COSTS` | — | Prices in Inspect's `--model-cost-config` format (below). Enables cost reporting and estimates. |
| `INSPECT_OPS_CONFIRM_ABOVE_USD` | `10` | Launches estimated above this need human confirmation. |
| `INSPECT_OPS_CONFIRM_ABOVE_SAMPLES` | `200` | If cost can't be estimated, launches with more sample-epochs than this need confirmation. |
| `INSPECT_OPS_MAX_USD` | — | Hard cap. Launches estimated above it are refused. When the cost can't be estimated, every launch needs human confirmation, whatever its size. |
| `INSPECT_OPS_REQUIRE_ELICITATION` | on | Only a human answer to an elicitation can approve a gated launch. Set to `0` to allow the `confirm=true` fallback for clients without elicitation support. |
| `INSPECT_OPS_LOG_PATHS` | — | Extra directories (separated like `INSPECT_OPS_TASK_PATHS`) whose `.eval`/`.json` logs the results tools may read. `INSPECT_OPS_HOME` and the task paths are always allowed. |

Inspect does not ship prices, so supply them:

```yaml
# model-costs.yaml — $ per million tokens
anthropic/claude-sonnet-4-5: {input: 3.0, output: 15.0, input_cache_write: 3.75, input_cache_read: 0.30}
```

## The cost gate

Before launching, `start_eval` loads the task in a short-lived subprocess to count samples. It then multiplies by epochs (and `limit`). Tokens per sample-epoch come from the newest finished run of the same task, preferring the same model. The price comes from your cost file. If the estimate is above `INSPECT_OPS_CONFIRM_ABOVE_USD` (or there is no estimate and the run is large), the server asks:

> Launch toy_tasks.py@toy_qa on anthropic/claude-sonnet-4-5? This will cost about $340.00 across 500 samples x 1 epochs = 500 sample-epochs. Proceed?

- **Clients with elicitation** get a confirmation form. The question goes over whichever transport the connection negotiated: a mid-call `elicitation/create` on protocol ≤ 2025-11-25, or an `InputRequiredResult` round trip on 2026-07-28. Both are tested.
- **Clients without elicitation** get `status: "confirmation_required"` with the estimate. By default that is final: the agent can't approve its own spending. If you set `INSPECT_OPS_REQUIRE_ELICITATION=0`, the agent may show the estimate to the user and call again with `confirm=true`. Nothing checks that the user really agreed, so only do this with an agent you trust.

**Claude Desktop:** when tested in December 2026, Claude Desktop didn't show the confirmation form, so gated launches are blocked there by default, even if you tell Claude to go ahead. To launch a larger eval, set one of these in the server's `env` and restart Claude Desktop:

- `INSPECT_OPS_CONFIRM_ABOVE_USD`: raise it to an amount you're happy to spend without being asked. For models without a cost estimate, raise `INSPECT_OPS_CONFIRM_ABOVE_SAMPLES` instead.
- `INSPECT_OPS_REQUIRE_ELICITATION=0`: accept your approval in chat, with the caveat above. Consider also setting `INSPECT_OPS_MAX_USD` as a hard cap.

Every launch, decline, refusal and launch blocked for confirmation is appended to `$INSPECT_OPS_HOME/audit.jsonl` with its estimate. Launch entries also record the full command and how the launch was approved (`not_required`, `elicitation` or `confirm_flag`).

## Planning a run

`plan_eval` answers "how many samples do I need?" before you spend anything. Ask Claude, for example:

> I want to know if the new prompt loses more than 5 points on `toy_tasks.py@toy_qa`. How many samples do I need, and what will it cost?

It returns `samples_needed`, the cost of one run and what the cost gate would do with it, the same for 1, 2, 4 and 8 epochs when epoch noise can be measured, and `smallest_detectable_drop` for the whole dataset. `drop` is in score units, so `0.05` is 5 accuracy points.

The answer depends on how much per-sample scores differ between the two runs. The planner uses the best source it has:

1. **Two earlier runs** (`baseline` and `candidate`): measures it directly. This is the most reliable.
2. **One earlier run** (`baseline`, or the newest finished run of the task with at least 20 scored samples): takes the spread of scores from the run and assumes the two runs' scores correlate at 0.5 (`correlation`). It also reports `samples_needed_if_uncorrelated`, the cautious figure.
3. **No earlier run**: assumes right/wrong scores and `baseline_score` (0.5 if not given).

The sample size is for the two-sided paired test that `compare_runs` does, using the variance model from [Miller (2024)](https://arxiv.org/abs/2411.00640), with 80% power by default. Costs use the same token history and prices as the cost gate, or the tokens in the logs you pass if the server has no history for the task. `limit` takes the *first* samples of a dataset, so check that it isn't sorted by difficulty.

## How runs work

Each launch gets `$INSPECT_OPS_HOME/runs/<run_id>/` containing `meta.json`, `logs/` (Inspect's `--log-dir`), `output.txt` and `exit.json`. A small supervisor process runs `inspect eval` in its own process group and records the exit code. That means:

- Runs **survive MCP server restarts**. Status is rebuilt from disk and the Inspect log.
- `inspect view --log-dir ~/.inspect-ops/runs/<run_id>/logs` works as usual.
- Cancelling signals the whole process group, so sandbox cleanup runs.

**About "returns a Task":** the Python MCP SDK (2.4) has the wire types for MCP Tasks but no server runtime for them. `start_eval` therefore returns a handle shaped like an MCP Task (`taskId`, `status`, `statusMessage`, `createdAt`, `lastUpdatedAt`, `pollInterval`), and `get_status` / `cancel_eval` play the roles of `tasks/get` / `tasks/cancel`. Moving to native Tasks later only changes the transport. The state model already matches.

## Statistics in `compare_runs` and `compare_many`

- The unit of analysis is the **sample**. Scores are averaged over epochs within each sample, then paired by sample id. This avoids pseudo-replication from treating epochs as independent.
- The delta is `mean(b − a)` over shared samples.
- **Right/wrong scores** (every per-sample score is 0 or 1): the p-value is an exact McNemar test and the CI is Newcombe's interval for paired proportions.
- **Other scores**, including right/wrong scores averaged over epochs: the p-value is a two-sided paired sign-flip permutation test, computed exactly when feasible and by Monte Carlo otherwise. The CI is a percentile bootstrap over samples (10k resamples by default). `p_method` and `ci_method` say what was used.
- `significant` means the p-value is below `1 - confidence`. In `compare_many` it uses the Holm-adjusted p-value.
- **Outcome groups**: a sample counts as right when its epoch-averaged score is above `right_above` (default 0.5). Scores outside 0–1 are only grouped if you set it.
- **Epochs**: `by_epoch` gives the delta in each epoch and the samples whose score changed between epochs. It is descriptive only.
- Non-numeric scores (`C`/`I`/`P`) are converted with Inspect's `value_to_float`. Dict-valued scores become `scorer.key`.
- Samples that errored are excluded. `pairing` counts matched, unmatched and errored samples for each run separately, and a warning says how the other run scored on the errored ones, because losing hard samples to errors can make a run look better than it is.
- Warnings also flag: different tasks or task versions, samples with the same id but different content, incomplete runs, unmatched samples, and n < 30.

## Development

From a clone of the repository:

```bash
uv pip install -e '.[dev]'
pytest            # 54 tests, ~5 min; launches real `inspect eval` subprocesses
```

The tests need no API keys or network. The package registers an offline `toy/<name>` model with Inspect: it answers with fixed text, reports deterministic token usage, and takes `-M delay=0.3` for slow runs. `examples/toy_tasks.py` uses it. Run `start_eval(task="toy_tasks.py@toy_qa", model="toy/a")` for a free dry run of the whole loop.

## Limitations / next

- **Inspect version pin**: the server uses a few private Inspect APIs, all in `src/inspect_ops_mcp/_compat.py`, so `pyproject.toml` pins `inspect-ai` to tested versions (`<=0.3.298`). To upgrade, raise the pin and run the tests.

- **Harbor** (v2): add a second backend behind the same tools, using the Harbor CLI and task format.
- **Dashboard**: verified against a simulated MCP Apps host (handshake plus a tool-result notification, light and dark). Not yet tested in a production host.
- Native **MCP Tasks** once the SDK ships a server runtime for them.
- Cost estimates need one finished run of the task first; until then the gate falls back to the sample-count threshold. A cheap `limit=5` smoke run gives the estimator its baseline.
- `rerun_failed(run_id)` (via Inspect's `eval-retry`) and progress notifications are natural follow-ups.

## Releasing

Releases are published to PyPI by `.github/workflows/publish.yml` when a `v*` tag is pushed. The workflow runs the test suite, checks that the tag matches the version in `pyproject.toml` and `server.json`, builds, and uploads with [trusted publishing](https://docs.pypi.org/trusted-publishers/) (no API token).

One-time setup: on pypi.org, add a pending trusted publisher for project `inspect-ops-mcp` with owner `balajeekalyan`, repository `inspect-ops-mcp`, workflow `publish.yml` and environment `pypi`. In the GitHub repo settings, create an environment named `pypi` (optionally with required reviewers, so every release waits for your approval).

To release: bump the version in `pyproject.toml` and `server.json`, add a `CHANGELOG.md` entry, commit, then `git tag -a vX.Y.Z -m vX.Y.Z && git push origin main vX.Y.Z`.

## License

MIT. See [LICENSE](LICENSE).
