import json
from pathlib import Path

import pytest

from inspect_ops_mcp.config import Settings

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(home=tmp_path / "home", task_paths=[EXAMPLES])


@pytest.fixture
def priced_settings(tmp_path: Path) -> Settings:
    """toy/pricey costs $1000 per M input and output tokens: ~$0.15 per sample-epoch."""
    costs = tmp_path / "costs.json"
    price = {"input": 1000.0, "output": 1000.0, "input_cache_write": 0.0, "input_cache_read": 0.0}
    costs.write_text(json.dumps({"toy/pricey": price, "toy/cheap": {**price, "input": 0.1, "output": 0.1}}))
    return Settings(home=tmp_path / "home", task_paths=[EXAMPLES], model_cost_config=costs, confirm_above_usd=1.0)
