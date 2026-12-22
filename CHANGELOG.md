# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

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

[0.1.1]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.1.1
[0.1.0]: https://github.com/balajeekalyan/inspect-ops-mcp/releases/tag/v0.1.0
