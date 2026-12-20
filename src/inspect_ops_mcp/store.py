"""Run registry: one directory per launched eval under $INSPECT_OPS_HOME/runs/<run_id>/.

    meta.json   launch spec, command, pid, timestamps, cancel requests
    logs/       Inspect --log-dir (the .eval log)
    output.txt  stdout/stderr of `inspect eval`
    exit.json   written by the supervisor when the eval process exits

State lives on disk, so runs survive MCP server restarts and can be inspected
with `inspect view --log-dir <run>/logs`.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import url2pathname

from inspect_ai.log import list_eval_logs

from mcp.server.mcpserver.exceptions import ToolError

from ._compat import model_info_without_provider
from ._runner import CANCEL_FILE
from .logs import read_header, read_summaries

_WINDOWS = sys.platform == "win32"


def _win_pid_alive(pid: int) -> bool:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # access denied: exists but isn't ours
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)

_RUN_ID = re.compile(r"^run_[0-9]{8}-[0-9]{6}_[0-9a-f]{6}$")

POLL_INTERVAL_MS = 5000


def _iso(ts: float | None) -> str | None:
    return None if ts is None else datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


@dataclass
class LaunchSpec:
    task: str
    model: str
    solver: str | None = None
    epochs: int | None = None
    limit: int | None = None
    sandbox: str | None = None
    task_args: dict[str, Any] | None = None
    model_args: dict[str, Any] | None = None
    max_samples: int | None = None
    extra_args: list[str] | None = None


class RunStore:
    def __init__(self, home: Path, log_roots: list[Path] | None = None) -> None:
        self.home = home
        # Local logs that resolve_log may open: the run store plus any extra directories configured.
        self.log_roots = [p.resolve() for p in [home, *(log_roots or [])]]
        self.runs_dir = home / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    # ---- audit -----------------------------------------------------------
    def audit(self, event: str, **fields: Any) -> None:
        rec = {"ts": _iso(time.time()), "event": event, **fields}
        with open(self.home / "audit.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    # ---- records ---------------------------------------------------------
    def run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.match(run_id):
            raise ValueError(f"not a run id: {run_id!r}")
        d = self.runs_dir / run_id
        if not d.is_dir():
            raise KeyError(f"unknown run: {run_id}")
        return d

    def meta(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.run_dir(run_id) / "meta.json").read_text())

    def _write_meta(self, run_id: str, meta: dict[str, Any]) -> None:
        d = self.runs_dir / run_id
        tmp = d / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2, default=str))
        tmp.replace(d / "meta.json")

    def list_run_ids(self) -> list[str]:
        return sorted((p.name for p in self.runs_dir.iterdir() if _RUN_ID.match(p.name)), reverse=True)

    def log_file(self, run_id: str) -> str | None:
        logs = list_eval_logs(str(self.run_dir(run_id) / "logs"), recursive=False)
        return logs[0].name if logs else None

    def resolve_log(self, ref: str) -> str:
        """A run id from start_eval, or the path/URI of any existing Inspect log file."""
        if _RUN_ID.match(ref):
            f = self.log_file(ref)
            if f is None:
                raise KeyError(f"run {ref} has not written a log yet")
            return f
        if ref.startswith(("s3://", "gs://", "az://")):
            return ref
        # Inspect writes Windows log URIs as file://C:/..., so the drive lands in the netloc: keep both parts.
        path = Path(url2pathname(ref.removeprefix("file://"))) if ref.startswith("file://") else Path(ref).expanduser()
        if not path.exists():
            raise KeyError(f"{ref!r} is neither a run id nor an existing log file")
        path = path.resolve()
        if path.suffix not in (".eval", ".json") or not path.is_file():
            raise ToolError(f"{ref!r} is not an Inspect log file (.eval or .json)")
        if not any(path.is_relative_to(root) for root in self.log_roots):
            raise ToolError(
                f"{ref!r} is outside the directories this server may read logs from "
                f"({', '.join(map(str, self.log_roots))}); add its folder to INSPECT_OPS_LOG_PATHS")
        return str(path)

    # ---- launch ----------------------------------------------------------
    def build_command(self, spec: LaunchSpec, log_dir: Path, cost_config: Path | None = None) -> list[str]:
        cmd = [sys.executable, "-m", "inspect_ai", "eval", spec.task, "--model", spec.model,
               "--log-dir", str(log_dir), "--display", "plain", "--log-format", "eval"]
        if spec.solver:
            cmd += ["--solver", spec.solver]
        if spec.epochs:
            cmd += ["--epochs", str(spec.epochs)]
        if spec.limit:
            cmd += ["--limit", str(spec.limit)]
        if spec.sandbox:
            cmd += ["--sandbox", spec.sandbox]
        if spec.max_samples:
            cmd += ["--max-samples", str(spec.max_samples)]
        for k, v in (spec.task_args or {}).items():
            cmd += ["-T", f"{k}={json.dumps(v) if not isinstance(v, str) else v}"]
        for k, v in (spec.model_args or {}).items():
            cmd += ["-M", f"{k}={json.dumps(v) if not isinstance(v, str) else v}"]
        if cost_config:
            cmd += ["--model-cost-config", str(cost_config)]
        cmd += list(spec.extra_args or [])
        return cmd

    def launch(self, spec: LaunchSpec, cwd: Path, extra_meta: dict[str, Any] | None = None,
               model_cost: dict[str, float] | None = None) -> str:
        run_id = f"run_{datetime.now(timezone.utc):%Y%m%d-%H%M%S}_{secrets.token_hex(3)}"
        d = self.runs_dir / run_id
        (d / "logs").mkdir(parents=True)
        cost_config = None
        # Inspect aborts the eval if its cost config names a model missing from its model database,
        # so hand it only this model's price, and only for models it knows. Costs for the rest are
        # computed from the price table when results are read.
        if model_cost is not None and model_info_without_provider(spec.model) is not None:
            cost_config = d / "model_cost.json"
            cost_config.write_text(json.dumps({spec.model: model_cost}))
        cmd = self.build_command(spec, d / "logs", cost_config)
        out = open(d / "output.txt", "wb")
        if _WINDOWS:
            # Own process group (detached from the server's Ctrl+C) and no console window popping up.
            detach: dict[str, Any] = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        else:
            detach = {"start_new_session": True}
        proc = subprocess.Popen(
            [sys.executable, "-m", "inspect_ops_mcp._runner", str(d), "--", *cmd],
            cwd=cwd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **detach,
        )
        out.close()
        self._procs[run_id] = proc
        meta = {"run_id": run_id, "spec": spec.__dict__, "command": cmd, "cwd": str(cwd), "pid": proc.pid,
                "created_at": time.time(), **(extra_meta or {})}
        self._write_meta(run_id, meta)
        self.audit("launch", run_id=run_id, pid=proc.pid, command=cmd, **(extra_meta or {}))
        return run_id

    # ---- liveness / status ----------------------------------------------
    def _alive(self, run_id: str, pid: int) -> bool:
        proc = self._procs.get(run_id)
        if proc is not None:
            return proc.poll() is None
        if (self.runs_dir / run_id / "exit.json").exists():
            return False
        if _WINDOWS:
            return _win_pid_alive(pid)  # os.kill(pid, 0) would terminate the process on Windows
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def status(self, run_id: str) -> dict[str, Any]:
        """Status shaped like an MCP Task (taskId/status/statusMessage/pollInterval) plus eval details."""
        meta = self.meta(run_id)
        d = self.run_dir(run_id)
        alive = self._alive(run_id, meta["pid"])
        log_file = self.log_file(run_id)
        header = read_header(log_file) if log_file else None
        exit_info = json.loads((d / "exit.json").read_text()) if (d / "exit.json").exists() else None

        completed = errored = 0
        if log_file:
            try:
                summaries = read_summaries(log_file)
                completed = sum(1 for s in summaries if s.completed is not False)
                errored = sum(1 for s in summaries if s.error)
            except Exception:
                pass
        total = None
        if header is not None:
            n = header.eval.dataset.samples or 0
            limit = meta["spec"].get("limit")
            total = (min(n, limit) if limit else n) * (header.eval.config.epochs or 1)
            if header.results is not None:
                total = header.results.total_samples or total

        log_status = header.status if header else None
        if alive:
            status = "working"
            message = f"{completed}/{total if total is not None else '?'} samples complete"
            if meta.get("cancel_requested_at"):
                message = "cancelling: " + message
        elif log_status == "success":
            status, message = "completed", f"completed {completed} samples"
        elif log_status == "cancelled" or meta.get("cancel_requested_at"):
            status, message = "cancelled", f"cancelled after {completed} samples"
        else:
            status = "failed"
            if header is not None and header.error is not None:
                message = header.error.message
            else:
                tail = (d / "output.txt").read_text(errors="replace")[-1500:] if (d / "output.txt").exists() else ""
                code = exit_info["exit_code"] if exit_info else "unknown (process gone)"
                message = f"eval process exited ({code}) " + (f"; output tail:\n{tail}" if tail else "")

        last = max((p.stat().st_mtime for p in [d / "meta.json", d / "output.txt", *(d / "logs").glob("*")]
                    if p.exists()), default=meta["created_at"])
        return {
            "taskId": run_id,
            "status": status,
            "statusMessage": message,
            "createdAt": _iso(meta["created_at"]),
            "lastUpdatedAt": _iso(last),
            "pollInterval": POLL_INTERVAL_MS if status == "working" else None,
            "task": meta["spec"]["task"],
            "model": meta["spec"]["model"],
            "progress": {"completed": completed, "total": total, "errors": errored},
            "log_status": log_status,
            "log_file": log_file,
            "exit_code": exit_info["exit_code"] if exit_info else None,
        }

    # ---- cancel ----------------------------------------------------------
    def cancel(self, run_id: str, grace_s: float = 20.0) -> dict[str, Any]:
        meta = self.meta(run_id)
        pid = meta["pid"]
        if not self._alive(run_id, pid):
            return self.status(run_id)
        meta["cancel_requested_at"] = time.time()
        self._write_meta(run_id, meta)
        self.audit("cancel", run_id=run_id, pid=pid)
        if _WINDOWS:
            return self._cancel_windows(run_id, pid, grace_s)
        # SIGINT lets Inspect finish writing a 'cancelled' log; escalate if it doesn't stop.
        for sig, wait in ((signal.SIGINT, grace_s), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            deadline = time.time() + wait
            while time.time() < deadline:
                if not self._alive(run_id, pid) and self._group_gone(pid):  # _alive reaps first
                    break
                time.sleep(0.2)
            else:
                continue
            break
        return self.status(run_id)

    def _cancel_windows(self, run_id: str, pid: int, grace_s: float) -> dict[str, Any]:
        # The eval's watcher thread turns this file into a Ctrl+C, so Inspect writes a 'cancelled' log.
        (self.runs_dir / run_id / CANCEL_FILE).touch()
        deadline = time.time() + grace_s
        while time.time() < deadline:
            if not self._alive(run_id, pid):
                return self.status(run_id)
            time.sleep(0.2)
        # Didn't stop in time: kill the supervisor and everything under it (sandboxes included).
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
        deadline = time.time() + 5.0
        while time.time() < deadline and self._alive(run_id, pid):
            time.sleep(0.2)
        return self.status(run_id)

    @staticmethod
    def _group_gone(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False
