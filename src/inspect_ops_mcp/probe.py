"""Describe tasks by loading them in a short-lived subprocess.

Loading a task runs user code and may download a dataset, so it happens out of
process with a timeout rather than inside the MCP server.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPT = r"""
import json, sys
from inspect_ops_mcp._compat import load_tasks, registry_info, is_registry_object
spec, args = sys.argv[1], json.loads(sys.argv[2])
out = []
for t in load_tasks([spec], args):
    def names(objs):
        objs = objs if isinstance(objs, list) else [objs]
        res = []
        for o in objs:
            try: res.append(registry_info(o).name if is_registry_object(o) else getattr(o, "__name__", repr(o)))
            except Exception: res.append(repr(o))
        return res
    sb = t.sandbox
    out.append({
        "name": t.name,
        "version": t.version,
        "samples": len(t.dataset),
        "dataset": t.dataset.name,
        "solver": names(t.solver),
        "scorer": names(t.scorer) if t.scorer else [],
        "sandbox": None if sb is None else {"type": sb.type, "config": str(sb.config) if sb.config else None},
        "epochs": getattr(t.epochs, "epochs", t.epochs) if t.epochs else 1,
        "message_limit": t.message_limit, "token_limit": t.token_limit, "time_limit": t.time_limit,
        "metadata": t.metadata,
    })
print("@@PROBE@@" + json.dumps(out, default=str))
"""


def probe_task(spec: str, task_args: dict[str, Any] | None, cwd: Path, timeout: float = 120) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, spec, json.dumps(task_args or {})],
        cwd=cwd, capture_output=True, text=True, timeout=timeout,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("@@PROBE@@"):
            return json.loads(line[len("@@PROBE@@"):])
    raise RuntimeError(f"could not load task {spec!r}: {(proc.stderr or proc.stdout).strip()[-2000:]}")
