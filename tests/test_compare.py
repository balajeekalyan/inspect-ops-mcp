"""compare_runs, compare_many and plan_eval on synthetic logs (no eval is launched)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalError, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ModelOutput, ModelUsage
from inspect_ai.scorer import Score
from mcp import Client

from inspect_ops_mcp.server import build_server

pytestmark = pytest.mark.anyio
TASK = "toy_tasks.py@toy_qa"


@pytest.fixture
def make_log(tmp_path, settings):
    """make_log(name, {id: [value per epoch]}): 'E' is an errored epoch."""
    logs = tmp_path / "logs"
    logs.mkdir()

    def make(name: str, scores: dict[str, list], model: str = "toy/a", task: str = "toy_qa", version=0,
             question: str = "Question") -> str:
        samples = []
        for sid, values in scores.items():
            for epoch, v in enumerate(values, 1):
                s = EvalSample(id=sid, epoch=epoch, input=f"{question} {sid}?", target="t",
                               output=ModelOutput.from_content(model, "x"),
                               model_usage={model: ModelUsage(input_tokens=100, output_tokens=50, total_tokens=150)})
                if v == "E":
                    s.error = EvalError(message="timeout", traceback="", traceback_ansi="")
                else:
                    s.scores = {"includes": Score(value=v)}
                samples.append(s)
        log = EvalLog(status="success", samples=samples, eval=EvalSpec(
            created="2026-12-01T00:00:00+00:00", task=task, task_version=version, model=model,
            dataset=EvalDataset(samples=len(scores)), config=EvalConfig(epochs=max(map(len, scores.values())))))
        path = logs / f"{name}.eval"
        write_eval_log(log, str(path))
        return str(path)

    make.settings = replace(settings, log_paths=[logs])
    return make


async def call(s, tool: str, **args):
    async with Client(build_server(s)) as c:
        r = await c.call_tool(tool, args)
        if r.is_error:
            return r.content[0].text
        return r.structured_content or json.loads(r.content[0].text)


def runs_from(cells: dict[str, tuple[str, str]]) -> tuple[dict, dict]:
    return {i: [a] for i, (a, _) in cells.items()}, {i: [b] for i, (_, b) in cells.items()}


async def test_outcome_groups_and_exact_test(make_log):
    cells = {f"rr{i}": ("C", "C") for i in range(20)} | {f"ww{i}": ("I", "I") for i in range(4)} \
        | {f"rw{i}": ("C", "I") for i in range(9)} | {f"wr{i}": ("I", "C") for i in range(1)}
    a, b = runs_from(cells)
    r = await call(make_log.settings, "compare_runs", a=make_log("a", a), b=make_log("b", b), max_ids=3)
    o = r["outcomes"]
    assert {k: v["count"] for k, v in o.items() if k != "right_above"} == {
        "both_right": 20, "both_wrong": 4, "right_to_wrong": 9, "wrong_to_right": 1}
    assert o["both_wrong"]["samples"] == ["ww0", "ww1", "ww2"] and o["wrong_to_right"]["samples"] == ["wr0"]
    assert r["p_method"] == "exact_mcnemar" and r["p_value"] == pytest.approx(2 * 11 / 2**10)
    assert r["ci_method"] == "newcombe" and r["ci"][1] < 0 and r["significant"]
    assert r["by_epoch"] is None and r["warnings"] == []


async def test_epochs_use_the_sample_as_the_unit(make_log):
    a = {f"q{i}": ["C", "C", "C", "I"] for i in range(6)}
    b = {f"q{i}": ["C", "I", "I", "I"] for i in range(6)}
    r = await call(make_log.settings, "compare_runs", a=make_log("a", a), b=make_log("b", b))
    # 6 samples that all moved the same way: p = 2/2^6. Treating the 24 epochs as pairs would give 2/2^12.
    assert r["p_method"] == "exact_sign_flip" and r["p_value"] == pytest.approx(2 / 2**6)
    assert [e["delta"] for e in r["by_epoch"]["epochs"]] == [0, -1, -1, 0]
    assert r["by_epoch"]["unstable_a"]["count"] == 6 and r["outcomes"]["right_to_wrong"]["count"] == 6


async def test_errors_on_hard_samples_are_flagged(make_log):
    # b errors on exactly the samples a fails (the case raised in inspect_ai#7530)
    a = {f"q{i}": ["I" if i < 5 else "C"] for i in range(40)} | {"only_a": ["C"]}
    b = {f"q{i}": ["E" if i < 5 else "C"] for i in range(40)}
    r = await call(make_log.settings, "compare_runs", a=make_log("a", a), b=make_log("b", b))
    assert r["delta"] == 0 and r["n_paired"] == 35
    assert r["pairing"]["a"] == {"samples": 41, "matched": 35, "unmatched": 1, "other_not_scored": 5, "errored": 0,
                                 "unscored": 0, "partly_errored": 0}
    assert r["pairing"]["b"]["errored"] == 5 and r["pairing"]["b"]["unmatched"] == 0
    assert any("b errored on 5 samples" in w and "flatter b" in w for w in r["warnings"])


async def test_mismatched_datasets_and_versions_are_flagged(make_log):
    s = {f"q{i}": ["C"] for i in range(30)}
    r = await call(make_log.settings, "compare_runs", a=make_log("a", s),
                   b=make_log("b", s, version=2, question="Other"))
    assert any("30 samples have the same id but a different input" in w for w in r["warnings"])
    assert any("task versions: 0 vs 2" in w for w in r["warnings"])


async def test_scores_off_the_unit_scale_need_a_cutoff(make_log):
    a = make_log("a", {f"q{i}": [i] for i in range(10)})
    b = make_log("b", {f"q{i}": [i + 1] for i in range(10)})
    assert (await call(make_log.settings, "compare_runs", a=a, b=b))["outcomes"] is None
    r = await call(make_log.settings, "compare_runs", a=a, b=b, right_above=5)
    assert r["outcomes"]["wrong_to_right"]["samples"] == ["q5"]


async def test_compare_many(make_log):
    ids = [f"q{i:02d}" for i in range(40)]
    base = make_log("base", {i: ["C" if n < 30 else "I"] for n, i in enumerate(ids)})
    worse = make_log("worse", {i: ["C" if n < 20 else "I"] for n, i in enumerate(ids)}, model="toy/b")
    same = make_log("same", {i: ["C" if n < 30 else "I"] for n, i in enumerate(ids[:-2])}, model="toy/c")
    r = await call(make_log.settings, "compare_many", baseline=base, candidates=[worse, same])
    assert r["n_shared"] == 38 and [x["samples_scored"] for x in r["runs"]] == [40, 40, 38]
    w, s = r["comparisons"]
    assert w["right_to_wrong"] == 10 and w["p_value"] == pytest.approx(2 / 2**10)
    assert w["p_adjusted"] == pytest.approx(2 * w["p_value"]) and w["significant"] and not s["significant"]
    o = r["outcomes"]
    assert (o["all_right"]["count"], o["all_wrong"]["count"], o["split"]["count"]) == (20, 8, 10)
    assert o["split"]["samples"][0] == {"id": "q20", "scores": [1, 0, 1]}
    assert any("2 samples of baseline" in x and "candidate 2 has the fewest" in x for x in r["warnings"])


# ---------------------------------------------------------------- plan_eval
@pytest.fixture
def priced(make_log, priced_settings):
    return replace(priced_settings, log_paths=make_log.settings.log_paths)


async def test_plan_from_a_baseline_log(make_log, priced):
    base = make_log("base", {f"q{i}": ["C" if i % 5 else "I"] for i in range(100)})
    r = await call(priced, "plan_eval", task=TASK, model="toy/pricey", drop=0.1, baseline=base, task_args={"n": 2000})
    assert r["baseline_mean"] == pytest.approx(0.8) and r["dataset_samples"] == 2000 and r["enough_samples"]
    n = r["samples_needed"]
    assert 100 < n < 300 < r["samples_needed_if_uncorrelated"]
    assert r["cost_usd"] == pytest.approx(n * 150 * 1000 / 1e6) and r["cost_gate"] == "needs_confirmation"
    assert r["start_eval_args"] == {"task": TASK, "model": "toy/pricey", "limit": n, "epochs": 1, "task_args": {"n": 2000}}
    assert r["smallest_detectable_drop"] < 0.05
    assert not (priced.home / "audit.jsonl").exists()  # nothing was launched


async def test_plan_when_the_dataset_is_too_small(make_log, priced):
    a = make_log("a", {f"q{i}": ["C", "I"] if i % 2 else ["C", "C"] for i in range(60)})
    b = make_log("b", {f"q{i}": ["C", "I"] if i % 3 else ["I", "C"] for i in range(60)})
    r = await call(priced, "plan_eval", task=TASK, model="toy/cheap", drop=0.05, baseline=a, candidate=b)
    assert not r["enough_samples"] and "start_eval_args" not in r and r["smallest_detectable_drop"] > 0.05
    needs = [o["samples_needed"] for o in r["by_epochs"]]
    assert [o["epochs"] for o in r["by_epochs"]] == [1, 2, 4, 8] and needs == sorted(needs, reverse=True)
    assert "paired differences" in r["basis"]


async def test_plan_without_history_says_what_it_assumed(settings):
    r = await call(settings, "plan_eval", task=TASK, model="toy/a", drop=0.1)
    assert "assuming" in r["basis"] and r["cost_usd"] is None and any("no price" in n for n in r["notes"])
    r = await call(settings, "plan_eval", task=TASK, model="toy/a", drop=0.1, baseline_score=0.05)
    assert "can't drop by" in r


async def test_plan_rejects_code_outside_task_paths(settings, tmp_path: Path):
    r = await call(settings, "plan_eval", task=str(tmp_path / "evil.py"), model="toy/a", drop=0.1)
    assert "INSPECT_OPS_TASK_PATHS" in r


async def test_unpairable_runs_explain_why(make_log):
    a, b = make_log("a", {"x": ["C"]}), make_log("b", {"y": ["C"]})
    assert "share no scored sample ids" in await call(make_log.settings, "compare_runs", a=a, b=b)
    assert "has no 'nope' scores" in await call(make_log.settings, "compare_many", baseline=a, candidates=[b], score="nope")
