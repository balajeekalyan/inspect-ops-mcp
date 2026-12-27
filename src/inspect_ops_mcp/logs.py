"""Read Inspect eval logs into flat, JSON-friendly rows."""

from __future__ import annotations

import os
import sys
import time
import zipfile
import zlib
from collections import defaultdict
from typing import Any, Callable, TypeVar

from inspect_ai.log import EvalLog, EvalSampleSummary, read_eval_log, read_eval_log_sample_summaries
from inspect_ai.model import ModelCost
from inspect_ai.scorer import value_to_float

from .costs import usages_cost

_to_float = value_to_float()

T = TypeVar("T")


# What reading a half-written .eval (zip) file raises. ValueError covers a missing zip directory and cut-off JSON.
_PARTIAL_READ_ERRORS = (ValueError, EOFError, zipfile.BadZipFile, zlib.error)


def _just_modified(log_file: str, within_s: float) -> bool:
    try:
        return time.time() - os.stat(log_file).st_mtime < within_s
    except OSError:  # not a local file
        return False


def retry_locked(fn: Callable[..., T], log_file: str, *args: Any, timeout_s: float = 5.0, **kwargs: Any) -> T:
    """Call fn(log_file, ...), retrying while Inspect is rewriting the log. A running eval rewrites its
    .eval file in place, so a read at that moment can find it locked (PermissionError, Windows only) or
    half-written. A log that hasn't changed recently is really corrupt, so its error is raised at once."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return fn(log_file, *args, **kwargs)
        except PermissionError:
            if sys.platform != "win32" or time.monotonic() > deadline:
                raise
        except _PARTIAL_READ_ERRORS:
            if time.monotonic() > deadline or not _just_modified(log_file, timeout_s):
                raise
        time.sleep(0.1)


def read_header(log_file: str) -> EvalLog:
    return retry_locked(read_eval_log, log_file, header_only=True)


def read_summaries(log_file: str) -> list[EvalSampleSummary]:
    return retry_locked(read_eval_log_sample_summaries, log_file)


def flatten_scores(scores: dict[str, Any] | None) -> dict[str, float | None]:
    """{"scorer": Score} -> {"scorer": float} (dict-valued scores become "scorer.key")."""
    out: dict[str, float | None] = {}
    for name, score in (scores or {}).items():
        value = getattr(score, "value", score)
        items = value.items() if isinstance(value, dict) else [(None, value)]
        for key, v in items:
            label = name if key is None else f"{name}.{key}"
            try:
                out[label] = None if v is None else float(_to_float(v))
            except (TypeError, ValueError):
                out[label] = None
    return out


def sample_row(s: EvalSampleSummary, costs: dict[str, ModelCost]) -> dict[str, Any]:
    usage = s.model_usage or {}
    return {
        "id": s.id,
        "epoch": s.epoch,
        "scores": flatten_scores(s.scores),
        "input_tokens": sum(u.input_tokens for u in usage.values()),
        "output_tokens": sum(u.output_tokens for u in usage.values()),
        "total_tokens": sum(u.total_tokens for u in usage.values()),
        "cost_usd": usages_cost(usage, costs) if usage else 0.0,
        "error": s.error,
        "limit": s.limit,
        "working_time_s": s.working_time,
    }


def sample_rows(log_file: str, costs: dict[str, ModelCost]) -> list[dict[str, Any]]:
    """Per sample-epoch rows; works on in-progress logs too (completed samples only)."""
    return [sample_row(s, costs) for s in read_summaries(log_file) if s.completed is not False]


def metrics(header: EvalLog) -> dict[str, dict[str, float]]:
    if header.results is None:
        return {}
    return {s.name: {k: m.value for k, m in s.metrics.items()} for s in header.results.scores}


def epoch_scores(rows: list[dict[str, Any]], score_key: str) -> dict[str, dict[int, float]]:
    """{sample id: {epoch: score}}, leaving out errored and unscored epochs."""
    acc: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        v = r["scores"].get(score_key)
        if v is not None and r["error"] is None:
            acc[str(r["id"])][r["epoch"]] = v
    return dict(acc)


def default_score_key(rows: list[dict[str, Any]]) -> str | None:
    for r in rows:
        if r["scores"]:
            return next(iter(r["scores"]))
    return None


def mean_tokens_per_sample(rows: list[dict[str, Any]]) -> tuple[float, float] | None:
    if not rows:
        return None
    n = len(rows)
    return sum(r["input_tokens"] for r in rows) / n, sum(r["output_tokens"] for r in rows) / n
