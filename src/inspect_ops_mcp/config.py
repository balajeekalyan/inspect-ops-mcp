"""Server settings, all from environment variables so any MCP client config can set them."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _float(name: str, default: float | None) -> float | None:
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


def _flag(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return default
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 1/0, true/false, yes/no or on/off, not {v!r}")


@dataclass(frozen=True)
class Settings:
    home: Path
    """Where run records, logs and the audit trail live (INSPECT_OPS_HOME)."""

    task_paths: list[Path] = field(default_factory=list)
    """Directories scanned by list_tasks, and the working dir for launches (INSPECT_OPS_TASK_PATHS)."""

    task_packages: list[str] = field(default_factory=list)
    """Installed packages whose registered tasks list_tasks also reports, e.g. inspect_evals."""

    model_cost_config: Path | None = None
    """Inspect --model-cost-config file ($/M tokens per model); enables cost tracking and estimates."""

    confirm_above_usd: float = 10.0
    """Launches estimated above this need human confirmation."""

    confirm_above_samples: int = 200
    """When cost can't be estimated, launches with more sample-epochs than this need confirmation."""

    max_usd: float | None = None
    """Hard cap: launches estimated above this are refused outright."""

    require_elicitation: bool = True
    """If true (the default), `confirm=true` cannot stand in for a human answer to an elicitation, so an
    agent can't approve its own spending. Set INSPECT_OPS_REQUIRE_ELICITATION=0 for clients without
    elicitation support, where the agent is trusted to ask the user before passing confirm=true."""

    log_paths: list[Path] = field(default_factory=list)
    """Extra directories whose .eval logs get_results/compare_runs/get_sample_transcript may read
    (INSPECT_OPS_LOG_PATHS), besides INSPECT_OPS_HOME and the task paths."""

    @classmethod
    def from_env(cls) -> "Settings":
        home = Path(os.environ.get("INSPECT_OPS_HOME", "~/.inspect-ops")).expanduser()
        paths = os.environ.get("INSPECT_OPS_TASK_PATHS", "")
        task_paths = [Path(p).expanduser().resolve() for p in paths.split(os.pathsep) if p] or [Path.cwd()]
        pkgs = [p.strip() for p in os.environ.get("INSPECT_OPS_TASK_PACKAGES", "").split(",") if p.strip()]
        costs = os.environ.get("INSPECT_OPS_MODEL_COSTS")
        return cls(
            home=home,
            task_paths=task_paths,
            task_packages=pkgs,
            model_cost_config=Path(costs).expanduser().resolve() if costs else None,
            confirm_above_usd=_float("INSPECT_OPS_CONFIRM_ABOVE_USD", 10.0) or 0.0,
            confirm_above_samples=int(_float("INSPECT_OPS_CONFIRM_ABOVE_SAMPLES", 200) or 0),
            max_usd=_float("INSPECT_OPS_MAX_USD", None),
            require_elicitation=_flag("INSPECT_OPS_REQUIRE_ELICITATION", True),
            log_paths=[Path(p).expanduser().resolve() for p in os.environ.get("INSPECT_OPS_LOG_PATHS", "").split(os.pathsep) if p],
        )
