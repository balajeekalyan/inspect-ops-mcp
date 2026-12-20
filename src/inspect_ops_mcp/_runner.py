"""Supervisor process for one eval: `python -m inspect_ops_mcp._runner <run_dir> -- <cmd...>`.

It runs in its own session (process group) so the eval outlives the MCP server,
and it records the child's exit code in <run_dir>/exit.json. cancel_eval signals
the whole group; this supervisor ignores SIGINT/SIGTERM so it can still record
how the child ended.
"""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path


CANCEL_FILE = "cancel.request"


def main() -> int:
    run_dir = Path(sys.argv[1])
    cmd = sys.argv[sys.argv.index("--") + 1 :]
    if sys.platform == "win32" and cmd[1:3] == ["-m", "inspect_ai"]:
        # No process-group signals on Windows: cancel_eval writes a file that this wrapper turns into a Ctrl+C.
        cmd = [cmd[0], "-m", "inspect_ops_mcp._cancellable", str(run_dir / CANCEL_FILE), "--", *cmd[3:]]
    child = subprocess.Popen(cmd)  # inherits stdout/stderr and the process group
    # set after Popen so the child keeps default signal handling
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    code = child.wait()
    tmp = run_dir / "exit.json.tmp"
    tmp.write_text(json.dumps({"exit_code": code, "finished_at": time.time()}))
    tmp.replace(run_dir / "exit.json")
    return code


if __name__ == "__main__":
    sys.exit(main())
