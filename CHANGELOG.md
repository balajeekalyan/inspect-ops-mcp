# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-26

### Added
- `plan_eval`: how many samples a comparison needs to detect a given score drop, what that costs, and
  the smallest drop the dataset can detect.
- `compare_many`: compare several runs with one baseline, with Holm-adjusted p-values.
- `compare_runs` groups samples as both right, both wrong or flipped, reports results by epoch, and counts
  matched, unmatched and errored samples for each run.
- `compare_runs` warns when errors may have removed hard samples, when task versions differ, and when
  samples with the same id have different content.

### Changed
- `compare_runs` uses an exact McNemar test and a Newcombe interval for right/wrong scores, and an exact
  permutation test for other scores when feasible. Before, both were always simulated, so values shift slightly.
- `significant` in `compare_runs` is now based on the p-value instead of the confidence interval.
- README: a new demo GIF showing `compare_many` and `plan_eval`.

### Fixed
- `get_status` and other tools that read logs could fail with "EOCD not found" when Inspect was rewriting the log
  at that moment. They now retry for up to 5 seconds.
- Symbols in the dashboard were garbled when the server ran on Windows.
- `compare_runs` errors such as "the runs share no scored sample ids" now reach the client.

## [0.1.3] - 2026-12-24

### Fixed
- Every tool now sets all four MCP annotation hints (`readOnlyHint`, `destructiveHint`,
  `idempotentHint`, `openWorldHint`).
- `describe_task` is no longer marked read-only, because it runs the task's code and may download its
  dataset. Tools that read logs are marked open-world, because they accept remote log URIs.

### Changed
- README: a demo GIF, and how to try the server on existing Inspect logs.

## [0.1.2] - 2026-12-22

### Fixed
- Launches blocked with `confirmation_required` are now recorded in `audit.jsonl`.
- The `confirmation_required` hint now explains that approval in chat can't be used, and names the
  settings the user can change.
- `start_eval` no longer describes `confirm` as a way to approve launches when
  `INSPECT_OPS_REQUIRE_ELICITATION` is on, where it has no effect.

### Changed
- README: how to launch larger evals from Claude Desktop, which didn't show the confirmation form.

## [0.1.1] - 2026-12-22

### Changed
- README: install steps now cover installing from PyPI and running with `uvx`, and explain
  that evals run in the server's own Python environment.

## [0.1.0] - 2026-12-19

First release.

### Added
- Tools: `list_tasks`, `describe_task`, `start_eval`, `get_status`, `list_runs`,
  `cancel_eval`, `get_results`, `compare_runs`, `get_sample_transcript`.
- Cost gate on `start_eval`: estimates from past runs and a model price file,
  human confirmation through elicitation, a hard cap (`INSPECT_OPS_MAX_USD`), and an
  audit log (`audit.jsonl`).
- Runs are supervised in the background and survive MCP server restarts.
- `compare_runs`: paired per-sample deltas, bootstrap CI and permutation p-value.
- MCP Apps dashboard for `get_results` and `compare_runs`.
- Offline `toy/<name>` model for free, deterministic test runs.
- stdio and streamable-HTTP transports.

[0.2.0]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.2.0
[0.1.3]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.1.3
[0.1.2]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.1.2
[0.1.1]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.1.1
[0.1.0]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.1.0
