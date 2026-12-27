"""Turn earlier runs (or assumptions) into a sample-size and cost plan for plan_eval."""

from __future__ import annotations

from typing import Any, Callable

from mcp.server.mcpserver.exceptions import ToolError

from .compare import Run
from .logs import default_score_key, epoch_scores
from .power import (
    MAX_SAMPLES,
    ScoreProfile,
    VarianceModel,
    detectable_drop,
    profile,
    required_samples,
)


def find_basis(rows: list[dict[str, Any]], score: str | None, min_samples: int) -> dict[str, dict[int, float]] | None:
    """The run's scores, if it has at least min_samples scored samples."""
    key = score or default_score_key(rows)
    scores = epoch_scores(rows, key) if key else {}
    return scores if len(scores) >= max(min_samples, 1) else None


def _variance_model(
    base: Run | None, cand: Run | None, baseline_score: float | None, score: str | None, correlation: float
) -> tuple[VarianceModel, str, str | None, list[str]]:
    """(model, basis text, score key, notes)."""
    if base is None:
        p = 0.5 if baseline_score is None else baseline_score
        flat = ScoreProfile(n=0, mean=p, variance=p * (1 - p), within=None, epochs=1.0, binary=True)
        why = ("no earlier run with enough samples; assuming right/wrong scores and a baseline accuracy of 0.5"
               if baseline_score is None else f"right/wrong scores with the given baseline accuracy {p:g}")
        return VarianceModel(flat, correlation=correlation), why, score, []

    key = score or default_score_key(base.rows)
    sa = find_basis(base.rows, key, 1)
    if key is None or sa is None:
        raise ToolError(f"{base.ref} has no scores for {key or 'any scorer'}")
    if cand is None:
        prof = profile({i: list(e.values()) for i, e in sa.items()})
        notes = [f"only {prof.n} samples in {base.ref}; the plan is rough"] if prof.n < 30 else []
        return VarianceModel(prof, correlation=correlation), f"score spread in {base.ref} ({prof.n} samples)", key, notes

    sb = find_basis(cand.rows, key, 1) or {}
    ids = sorted(set(sa) & set(sb))
    if len(ids) < 2:
        raise ToolError(f"the two earlier runs share {len(ids)} samples scored on '{key}'; at least 2 are needed")
    pa, pb = (profile({i: list(s[i].values()) for i in ids}) for s in (sa, sb))
    diffs = [sum(sb[i].values()) / len(sb[i]) - sum(sa[i].values()) / len(sa[i]) for i in ids]
    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
    notes = [f"only {len(ids)} paired samples to learn from; the plan is rough"] if len(ids) < 30 else []
    return (VarianceModel(pa, pb, paired_variance=var),
            f"paired differences between {base.ref} and {cand.ref} ({len(ids)} samples)", key, notes)


def plan_samples(
    *, task_name: str, dataset_samples: int, epochs: int, drop: float, base: Run | None, cand: Run | None,
    baseline_score: float | None, score: str | None, power: float, alpha: float, correlation: float,
    cost: Callable[[int], dict[str, Any]],
) -> dict[str, Any]:
    model, basis, key, notes = _variance_model(base, cand, baseline_score, score, correlation)
    mean = model.baseline.mean
    if model.binary and drop > mean:
        raise ToolError(f"a score of {mean:.3g} can't drop by {drop:g}" + (
            "; pass `baseline_score` or a `baseline` run" if base is None and baseline_score is None else ""))
    for r in (base, cand):
        if r is not None and r.task.split("/")[-1] != task_name.split("/")[-1]:
            notes.append(f"{r.ref} is a run of a different task ({r.task})")

    def option(k: int) -> dict[str, Any]:
        n = required_samples(model, drop, k, power, alpha)
        return {"epochs": k, "samples_needed": n, "enough_samples": n <= dataset_samples, **cost(n * k)}

    chosen = option(epochs)
    needed = chosen["samples_needed"]
    enough = chosen["enough_samples"]
    mde = detectable_drop(model, dataset_samples, epochs, power, alpha)
    options = [option(k) for k in sorted({1, 2, 4, 8, epochs})] if model.epochs_known else [chosen]

    shown = f"over {MAX_SAMPLES:,}" if needed >= MAX_SAMPLES else f"{needed:,}"
    price = "unknown cost" if chosen["cost_usd"] is None else f"about ${chosen['cost_usd']:,.2f}"
    summary = (f"Detecting a drop of {drop:g} with {power:.0%} power needs {shown} samples x {epochs} epochs "
               f"({price} per run); the dataset has {dataset_samples:,}.")
    if not enough:
        summary += (" That is not enough" + (f": the smallest drop it can detect is about {mde:.3g}."
                                             if mde is not None else " to detect any drop."))
        fitting = [o["epochs"] for o in options if o["enough_samples"]]
        if fitting:
            summary += f" With {min(fitting)} epochs it would be."
    if cand is None:
        notes.append(f"assumes the two runs' per-sample scores correlate at {correlation:g}; "
                     "pass two earlier runs (`baseline` and `candidate`) to measure this instead")
    if epochs > 1 and not model.epochs_known:
        notes.append("the earlier data has one epoch per sample, so extra epochs are assumed not to reduce noise")
    notes.append("cost is for one run; a new baseline run of the same size costs extra")
    if enough and needed < dataset_samples:
        notes.append("`limit` takes the first samples of the dataset: use the same limit for both runs, and check "
                     "that the dataset isn't sorted, e.g. by difficulty")
    out = {
        "kind": "plan", "summary": summary, "score": key, "drop": drop, "power": power, "alpha": alpha,
        "baseline_mean": mean, **chosen, "dataset_samples": dataset_samples,
        "smallest_detectable_drop": mde,
        "full_dataset": cost(dataset_samples * epochs),
        "by_epochs": options,
        "basis": basis,
        "method": "two-sided paired test on epoch-averaged scores, normal approximation (continuity-corrected for "
                  "right/wrong scores with one epoch)",
        "notes": notes,
    }
    if cand is None:
        cautious = VarianceModel(model.baseline, correlation=0.0)
        out["samples_needed_if_uncorrelated"] = required_samples(cautious, drop, epochs, power, alpha)
    return out
