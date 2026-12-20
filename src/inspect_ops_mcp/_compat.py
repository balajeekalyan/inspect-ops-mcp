"""Every private Inspect API this package relies on, in one place.

Inspect has no public equivalent for these, and private modules can change in any
release. pyproject.toml pins inspect-ai to the versions the test suite has passed
on; when raising that pin, run the tests and fix anything that breaks here.
"""

from __future__ import annotations

try:
    from inspect_ai._eval.loader import load_tasks
    from inspect_ai._util.registry import is_registry_object, registry_find, registry_info
    from inspect_ai.model._model_info import _get_model_info_direct as model_info_without_provider
except ImportError as e:  # pragma: no cover - only on an untested Inspect version
    import inspect_ai

    raise ImportError(
        f"inspect-ops-mcp is not compatible with inspect-ai {getattr(inspect_ai, '__version__', '?')}: {e}. "
        "Install a version allowed by inspect-ops-mcp's pyproject.toml."
    ) from e

__all__ = ["load_tasks", "is_registry_object", "registry_find", "registry_info", "model_info_without_provider"]
