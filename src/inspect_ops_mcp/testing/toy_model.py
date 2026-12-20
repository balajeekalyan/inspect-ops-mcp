"""An offline model provider for testing: `--model toy/<anything>`.

Always answers "Default output from mockllm/model" (same text as Inspect's
mockllm) but needs no tokenizer download, reports deterministic token usage,
and accepts `-M delay=<seconds>` to make runs slow enough to watch or cancel.
"""

import asyncio
from typing import Any

from inspect_ai.model import GenerateConfig, ModelAPI, ModelOutput, ModelUsage, modelapi

OUTPUT = "Default output from mockllm/model"


@modelapi(name="toy")
def toy() -> type[ModelAPI]:
    return ToyModel


class ToyModel(ModelAPI):
    def __init__(self, model_name: str, base_url: str | None = None, api_key: str | None = None,
                 config: GenerateConfig = GenerateConfig(), delay: float = 0.0, **_: Any) -> None:
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)
        self.delay = float(delay)

    async def generate(self, input, tools, tool_choice, config) -> ModelOutput:  # type: ignore[override]
        if self.delay:
            await asyncio.sleep(self.delay)
        prompt_words = sum(len(str(m.text).split()) for m in input)
        out = ModelOutput.from_content(model=self.model_name, content=OUTPUT)
        out.usage = ModelUsage(input_tokens=100 + prompt_words, output_tokens=50,
                               total_tokens=150 + prompt_words)
        return out
