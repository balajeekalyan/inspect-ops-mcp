"""Paired comparison of two or more eval logs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from inspect_ai.log import EvalLog, EvalSampleSummary
from inspect_ai.model import ModelCost
from mcp.server.mcpserver.exceptions import ToolError

from .logs import default_score_key, epoch_scores, read_header, read_summaries, sample_row
from .stats import PairedResult, holm, paired_compare

P_METHODS = {
    "exact_mcnemar": "two-sided exact McNemar test",
    "exact_sign_flip": "two-sided exact paired sign-flip permutation test",
    "monte_carlo_sign_flip": "two-sided paired sign-flip permutation test (Monte Carlo)",
}
CI_METHODS = {
    "newcombe": "Newcombe interval for paired proportions",
    "bootstrap": "percentile bootstrap interval over samples",
}


@dataclass
class Run:
    ref: str
    header: EvalLog
    summaries: list[EvalSampleSummary]
    rows: list[dict[str, Any]]

    @property
    def task(self) -> str:
        return self.header.eval.task

    @property
    def model(self) -> str:
        return self.header.eval.model


def load_run(ref: str, log_file: str, costs: dict[str, ModelCost]) -> Run:
    summaries = [s for s in read_summaries(log_file) if s.completed is not False]
    return Run(ref, read_header(log_file), summaries, [sample_row(s, costs) for s in summaries])


Scores = dict[str, dict[int, float]]


def _means(scores: Scores) -> dict[str, float]:
    return {i: sum(e.values()) / len(e) for i, e in scores.items()}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _score_key(runs: list[Run], score: str | None) -> tuple[str, list[Scores]]:
    key = score or default_score_key(runs[0].rows)
    if key is None:
        raise ToolError(f"{runs[0].ref} has no scored samples")
    all_scores = [epoch_scores(r.rows, key) for r in runs]
    for r, s in zip(runs, all_scores):
        if not s:
            have = sorted({k for row in r.rows for k in row["scores"]})
            raise ToolError(f"{r.ref} has no '{key}' scores; pass `score` explicitly (it has {have})")
    return key, all_scores


def _content(run: Run) -> dict[str, tuple[str, str]]:
    """{sample id: (input, target)} as text, to check that both runs saw the same samples."""
    def text(v: Any) -> str:
        return v if isinstance(v, str) else "\n".join(getattr(m, "text", str(m)) for m in v)
    return {str(s.id): (text(s.input), text(s.target)) for s in run.summaries}


def _mismatch_warnings(a: Run, b: Run) -> list[str]:
    """Reasons a paired comparison of these runs may not be like for like."""
    ea, eb = a.header.eval, b.header.eval
    out = []
    if a.task.split("/")[-1] != b.task.split("/")[-1]:
        out.append(f"different tasks: {a.task} vs {b.task}")
    elif ea.task_version != eb.task_version:
        out.append(f"different task versions: {ea.task_version} vs {eb.task_version}")
    if a.header.status != "success" or b.header.status != "success":
        out.append(f"not both complete (a: {a.header.status}, b: {b.header.status})")
    ca, cb = _content(a), _content(b)
    changed = sum(ca[i] != cb[i] for i in ca.keys() & cb.keys())
    if changed:
        out.append(f"{changed} samples have the same id but a different input or target in the two runs; "
                   "the datasets may differ")
    return out


def _pairing(run: Run, mine: Scores, other_run: Run, other: Scores) -> dict[str, int]:
    """Where each of a run's samples went. Errors are kept apart from missing samples because they
    often depend on the sample (e.g. timeouts on hard ones)."""
    ids = {str(r["id"]) for r in run.rows}
    errored = {str(r["id"]) for r in run.rows if r["error"]}
    other_ids = {str(r["id"]) for r in other_run.rows}
    scored = set(mine)
    return {
        "samples": len(ids),
        "matched": len(scored & set(other)),
        "unmatched": len(scored - other_ids),
        "other_not_scored": len((scored & other_ids) - set(other)),
        "errored": len(errored - scored),
        "unscored": len(ids - scored - errored),
        "partly_errored": len(errored & scored),
    }


def _error_warnings(name: str, run: Run, mine: Scores, other_name: str, other: dict[str, float],
                    common: list[str]) -> list[str]:
    """Flag samples lost to errors in one run, and how the other run did on them."""
    lost = [i for i in {str(r["id"]) for r in run.rows if r["error"]} - set(mine) if i in other]
    if not lost:
        return []
    on_lost, on_paired = _mean([other[i] for i in lost]), _mean([other[i] for i in common])
    text = (f"{name} errored on {len(lost)} samples that {other_name} scored; they are excluded. "
            f"{other_name} averaged {on_lost:.3g} on them and {on_paired:.3g} on the paired samples")
    if on_lost < on_paired:
        text += f", so leaving them out may flatter {name}"
    return [text]


def _right_above(means: list[dict[str, float]], right_above: float | None) -> float | None:
    """The cut-off between right and wrong; None if scores aren't on a 0-1 scale and none was given."""
    if right_above is not None:
        return right_above
    return 0.5 if all(0 <= v <= 1 for m in means for v in m.values()) else None


def _group(items: list[Any], max_ids: int) -> dict[str, Any]:
    return {"count": len(items), "samples": items[:max_ids]}


def _outcomes(ma: dict[str, float], mb: dict[str, float], common: list[str], cut: float | None,
              max_ids: int) -> dict[str, Any] | None:
    if cut is None:
        return None
    groups: dict[str, list[str]] = {"both_right": [], "both_wrong": [], "right_to_wrong": [], "wrong_to_right": []}
    for i in common:
        ra, rb = ma[i] > cut, mb[i] > cut
        name = ("both_right" if rb else "right_to_wrong") if ra else ("wrong_to_right" if rb else "both_wrong")
        groups[name].append(i)
    return {"right_above": cut, **{k: _group(v, max_ids) for k, v in groups.items()}}


def _by_epoch(sa: Scores, sb: Scores, common: list[str], max_ids: int) -> dict[str, Any] | None:
    """How stable the result is over epochs; None when both runs have one epoch."""
    if all(len(s[i]) == 1 for s in (sa, sb) for i in common):
        return None
    epochs = []
    for e in sorted({e for s in (sa, sb) for i in common for e in s[i]}):
        pairs = [(sa[i][e], sb[i][e]) for i in common if e in sa[i] and e in sb[i]]
        if pairs:
            epochs.append({"epoch": e, "n_paired": len(pairs), "mean_a": _mean([x for x, _ in pairs]),
                           "mean_b": _mean([y for _, y in pairs]), "delta": _mean([y - x for x, y in pairs])})

    def unstable(s: Scores) -> dict[str, Any]:
        return _group([i for i in common if len(set(s[i].values())) > 1], max_ids)
    return {"epochs": epochs, "unstable_a": unstable(sa), "unstable_b": unstable(sb)}


def _compare_arrays(ma: dict[str, float], mb: dict[str, float], ids: list[str], **kw: Any) -> PairedResult:
    return paired_compare(np.array([ma[i] for i in ids]), np.array([mb[i] for i in ids]), **kw)


def _stats(res: PairedResult) -> dict[str, Any]:
    return {"delta": res.delta, "ci": [res.ci_low, res.ci_high], "ci_method": res.ci_method,
            "se": None if np.isnan(res.se) else res.se,
            "p_value": res.p_value, "p_method": res.p_method,
            "b_better": res.b_better, "a_better": res.a_better, "ties": res.ties}


def _method(res: list[PairedResult]) -> str:
    cis = " / ".join(sorted({CI_METHODS[r.ci_method] for r in res}))
    ps = " / ".join(sorted({P_METHODS[r.p_method] for r in res}))
    return f"per-sample scores averaged over epochs, paired by sample id; {cis}; {ps}"


def compare_two(a: Run, b: Run, *, score: str | None, confidence: float, n_resamples: int, top_k: int, seed: int,
                right_above: float | None, max_ids: int) -> dict[str, Any]:
    key, (sa, sb) = _score_key([a, b], score)
    ma, mb = _means(sa), _means(sb)
    common = sorted(set(ma) & set(mb))
    if not common:
        raise ToolError("the runs share no scored sample ids; were they run on the same dataset?")
    res = _compare_arrays(ma, mb, common, n_resamples=n_resamples, confidence=confidence, seed=seed)
    diffs = sorted(((mb[i] - ma[i], i) for i in common), key=lambda t: t[0])

    warnings = _mismatch_warnings(a, b)
    pairing = {"a": _pairing(a, sa, b, sb), "b": _pairing(b, sb, a, sa)}
    only_a, only_b = pairing["a"]["unmatched"], pairing["b"]["unmatched"]
    if only_a or only_b:
        warnings.append(f"{only_a} samples only in a, {only_b} only in b were excluded")
    warnings += _error_warnings("b", b, sb, "a", ma, common) + _error_warnings("a", a, sa, "b", mb, common)
    if res.n < 30:
        warnings.append(f"only {res.n} paired samples; intervals are rough")
    p_text = "p<0.0001" if res.p_value < 0.0001 else f"p={res.p_value:.4f}"
    significant = res.p_value < 1 - confidence
    if significant != (res.ci_low > 0 or res.ci_high < 0):
        warnings.append("borderline: the p-value and the interval disagree about whether there is a difference")
    cut = _right_above([{i: m[i] for i in common} for m in (ma, mb)], right_above)

    def side(r: Run, mean: float) -> dict[str, Any]:
        return {"ref": r.ref, "task": r.task, "model": r.model, "mean": mean, "epochs": r.header.eval.config.epochs}
    return {
        "kind": "comparison",
        "a": side(a, res.mean_a),
        "b": side(b, res.mean_b),
        "score": key,
        "n_paired": res.n,
        **_stats(res),
        "confidence": confidence,
        "significant": significant,
        "summary": (f"b - a = {res.delta:+.4f} on '{key}' ({confidence:.0%} CI [{res.ci_low:+.4f}, {res.ci_high:+.4f}], "
                    f"{p_text}, n={res.n}); " + ("significant" if significant else "not significant")),
        "outcomes": _outcomes(ma, mb, common, cut, max_ids),
        "biggest_regressions": [{"id": i, "delta": d} for d, i in diffs[:top_k] if d < 0],
        "biggest_improvements": [{"id": i, "delta": d} for d, i in diffs[::-1][:top_k] if d > 0],
        "by_epoch": _by_epoch(sa, sb, common, max_ids),
        "pairing": pairing,
        "method": _method([res]),
        "warnings": warnings,
    }


def compare_many(runs: list[Run], *, score: str | None, confidence: float, n_resamples: int, seed: int,
                 right_above: float | None, max_ids: int) -> dict[str, Any]:
    """runs[0] is the baseline. Everything is computed on the samples that all runs scored, so the
    means and the differences are comparable with each other."""
    key, all_scores = _score_key(runs, score)
    means = [_means(s) for s in all_scores]
    common = sorted(set.intersection(*(set(m) for m in means)))
    if not common:
        raise ToolError("the runs share no scored sample ids; were they run on the same dataset?")
    names = ["baseline", *(f"candidate {i}" for i in range(1, len(runs)))]

    warnings = []
    for name, r, s, m in zip(names[1:], runs[1:], all_scores[1:], means[1:]):
        found = _mismatch_warnings(runs[0], r) + _error_warnings(name, r, s, "baseline", means[0], common)
        found += _error_warnings("baseline", runs[0], all_scores[0], name, m, common)
        warnings += [f"{name} (b) vs baseline (a): {w}" for w in found]
    dropped = {name: len(m) - len(common) for name, m in zip(names, means) if len(m) > len(common)}
    if dropped:
        fewest = names[min(range(len(runs)), key=lambda i: len(means[i]))]
        warnings.append("excluded because not every run scored them: "
                        + ", ".join(f"{n} samples of {name}" for name, n in dropped.items())
                        + f"; {fewest} has the fewest scored samples")
    if len(common) < 30:
        warnings.append(f"only {len(common)} shared samples; intervals are rough")

    cut = _right_above([{i: m[i] for i in common} for m in means], right_above)
    results = [_compare_arrays(means[0], m, common, n_resamples=n_resamples, confidence=confidence, seed=seed)
               for m in means[1:]]
    comparisons = []
    for name, r, m, res, p_adj in zip(names[1:], runs[1:], means[1:], results, holm([r.p_value for r in results])):
        flips = _outcomes(means[0], m, common, cut, 0)
        comparisons.append({
            "name": name, "ref": r.ref, "model": r.model, **_stats(res), "p_adjusted": p_adj,
            "significant": p_adj < 1 - confidence,
            "right_to_wrong": flips and flips["right_to_wrong"]["count"],
            "wrong_to_right": flips and flips["wrong_to_right"]["count"],
        })

    outcomes = None
    if cut is not None:
        all_right = [i for i in common if all(m[i] > cut for m in means)]
        all_wrong = [i for i in common if not any(m[i] > cut for m in means)]
        same = {*all_right, *all_wrong}
        split = [{"id": i, "scores": [m[i] for m in means]} for i in common if i not in same]
        outcomes = {"right_above": cut, "all_right": _group(all_right, max_ids),
                    "all_wrong": _group(all_wrong, max_ids), "split": _group(split, max_ids)}
    return {
        "kind": "multi_comparison",
        "score": key,
        "n_shared": len(common),
        "confidence": confidence,
        "runs": [{"name": name, "ref": r.ref, "task": r.task, "model": r.model, "mean": _mean([m[i] for i in common]),
                  "epochs": r.header.eval.config.epochs, "samples_scored": len(m)}
                 for name, r, m in zip(names, runs, means)],
        "comparisons": comparisons,
        "outcomes": outcomes,
        "method": _method(results) + "; a = baseline, b = candidate; p_adjusted is Holm-corrected for "
                  f"{len(comparisons)} comparisons and decides `significant`; intervals are not corrected",
        "warnings": warnings,
    }
