"""Reading a log while Inspect is rewriting it."""

import os
import threading
import time
from pathlib import Path

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ModelOutput

from inspect_ops_mcp.logs import read_header, read_summaries


@pytest.fixture
def half_written(tmp_path: Path) -> tuple[Path, bytes]:
    """A log cut off in the middle, and its full content."""
    path = tmp_path / "run.eval"
    write_eval_log(EvalLog(
        status="success",
        samples=[EvalSample(id=1, epoch=1, input="q", target="t", output=ModelOutput.from_content("toy/a", "x"))],
        eval=EvalSpec(created="2026-12-01T00:00:00+00:00", task="toy_qa", model="toy/a",
                      dataset=EvalDataset(samples=1), config=EvalConfig()),
    ), str(path))
    full = path.read_bytes()
    path.write_bytes(full[: len(full) // 2])
    return path, full


@pytest.mark.parametrize("read", [read_header, read_summaries])
def test_waits_for_a_log_that_is_being_rewritten(half_written, read):
    path, full = half_written
    writer = threading.Timer(0.5, path.write_bytes, [full])
    writer.start()
    try:
        assert read(str(path))
    finally:
        writer.join()


def test_a_log_that_stays_corrupt_fails_without_waiting(half_written):
    path, _ = half_written
    an_hour_ago = time.time() - 3600
    os.utime(path, (an_hour_ago, an_hour_ago))
    start = time.monotonic()
    with pytest.raises(ValueError):
        read_header(str(path))
    assert time.monotonic() - start < 3
