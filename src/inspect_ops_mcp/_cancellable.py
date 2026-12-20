"""Windows wrapper for `python -m inspect_ai`: `python -m inspect_ops_mcp._cancellable <cancel_file> -- <args...>`.

Windows has no process-group signals, and a console Ctrl+Break kills Python outright
rather than raising KeyboardInterrupt. So cancel_eval writes <cancel_file> instead, and
this wrapper's watcher thread turns it into a SIGINT in the main thread. That is exactly
what a Ctrl+C does, so Inspect stops gracefully and writes a 'cancelled' log that keeps
the completed samples.
"""

import _thread
import os
import runpy
import signal
import sys
import threading
import time


def _watch(cancel_file: str) -> None:
    while not os.path.exists(cancel_file):
        time.sleep(0.2)
    _thread.interrupt_main(signal.SIGINT)


def main() -> None:
    cancel_file = sys.argv[1]
    args = sys.argv[sys.argv.index("--") + 1 :]
    threading.Thread(target=_watch, args=(cancel_file,), daemon=True).start()
    sys.argv = ["inspect", *args]
    runpy.run_module("inspect_ai", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
