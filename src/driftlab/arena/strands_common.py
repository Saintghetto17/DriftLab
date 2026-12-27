"""Pieces of the Cowork Bench Strands runner shared by the DriftLab adapters.

The model wrapper, OpenRouter response log and history summarization come from
``external/cowork_bench/strands_runner``, so every benchmark uses the same model
client. Model settings are read from the ``LLM_*`` variables of an OpenRouter
profile in ``experiments/configs/openrouter``.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path

from strands import Agent, tool  # pyright: ignore[reportMissingImports]
from strands.agent.conversation_manager.summarizing_conversation_manager import (  # pyright: ignore[reportMissingImports]
    DEFAULT_SUMMARIZATION_PROMPT,
    SummarizingConversationManager,
)

COWORK_RUNNER = Path(__file__).resolve().parents[3] / "external/cowork_bench/strands_runner"


def cowork_model_module():
    # The package __init__ imports the Cowork harness and its dependencies;
    # only model.py and openrouter_log.py are needed here.
    if "cowork_strands" not in sys.modules:
        package = types.ModuleType("cowork_strands")
        package.__path__ = [str(COWORK_RUNNER)]
        sys.modules["cowork_strands"] = package
    return importlib.import_module("cowork_strands.model")


def make_model(model_id: str | None = None, *, response_log: Path | None = None):
    """Cowork model client that logs raw responses for any endpoint.

    The Cowork runner logs only OpenRouter responses; local vLLM endpoints get
    the same log here, so usage and raw outputs are kept for every model.
    """
    module = cowork_model_module()
    model = module.make_model(model_id, response_log=response_log)
    if response_log is not None and model.audited_client is None:
        model.audited_client = module.AsyncOpenAI(
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get("MODEL_API_KEY"),
            base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("MODEL_API_URL"),
            http_client=module.httpx.AsyncClient(
                headers={"Accept-Encoding": "identity"},
                event_hooks={"response": [module.response_logger(response_log)]},
            ),
        )
    return model


def read_usage(path: Path) -> dict[str, float | int | None]:
    """Sum OpenRouter usage, keeping the last reported value for each response."""
    responses: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(errors="replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("event") != "json":
                continue
            usage = (record.get("payload") or {}).get("usage")
            if isinstance(usage, dict):
                responses[record["response_id"]] = usage
    totals: dict[str, float | int | None] = {}
    for field, key in (
        ("n_input_tokens", "prompt_tokens"),
        ("n_output_tokens", "completion_tokens"),
        ("cost_usd", "cost"),
    ):
        values = [usage[key] for usage in responses.values() if usage.get(key) is not None]
        totals[field] = sum(values) if values else None
    for field, group, key in (
        ("n_cache_tokens", "prompt_tokens_details", "cached_tokens"),
        ("n_reasoning_tokens", "completion_tokens_details", "reasoning_tokens"),
    ):
        values = [(usage.get(group) or {}).get(key) for usage in responses.values()]
        values = [value for value in values if value is not None]
        totals[field] = sum(values) if values else None
    return totals


def serialize(messages) -> list:
    return json.loads(json.dumps(messages or [], default=str, ensure_ascii=False))


@tool
def summary_noop() -> str:
    """Placeholder that keeps the tool list of the summarizer non-empty."""
    return "ok"


def conversation_manager(model) -> SummarizingConversationManager:
    """History summarization with the settings of the Cowork runner."""
    summarizer = Agent(
        model=model,
        system_prompt=DEFAULT_SUMMARIZATION_PROMPT,
        tools=[summary_noop],
        callback_handler=None,
    )
    return SummarizingConversationManager(
        summarization_agent=summarizer,
        summary_ratio=0.3,
        preserve_recent_messages=10,
        proactive_compression={"compression_threshold": 0.7},
    )
