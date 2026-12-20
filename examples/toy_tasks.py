"""Toy Inspect tasks for exercising the server offline with `--model toy/<name>`.

The toy model (inspect_ops_mcp.testing) always answers
"Default output from mockllm/model", so the
`includes()` scorer marks a sample correct iff its target is a substring of that.
`variant` shifts which targets match, giving two runs that differ per sample.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import generate

_MATCHING = ["Default", "output", "mockllm", "model", "from"]


def _samples(n: int, variant: int) -> list[Sample]:
    out = []
    for i in range(n):
        # variant 0: every 2nd sample matches; variant 1: every 3rd sample matches
        hit = (i % 2 == 0) if variant == 0 else (i % 3 == 0)
        target = _MATCHING[i % len(_MATCHING)] if hit else f"nomatch-{i}"
        out.append(Sample(id=f"q{i:03d}", input=f"Question {i}?", target=target))
    return out


@task
def toy_qa(n: int = 30, variant: int = 0) -> Task:
    """Tiny QA task; score depends only on `variant`."""
    return Task(dataset=_samples(n, variant), solver=generate(), scorer=includes())
