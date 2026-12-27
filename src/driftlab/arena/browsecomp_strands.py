"""Strands agent for BrowseComp-Plus with the upstream search protocol.

Follows the main BrowseComp-Plus setting: a single ``search`` tool over the BM25
index with top-5 hits, snippets cut to 512 tokens of the Qwen3-0.6B tokenizer,
no ``get_document``, the ``QUERY_TEMPLATE_NO_GET_DOCUMENT`` prompt as the only
user message, and no limit on the number of searches. The run file has the
upstream format read by ``scripts_evaluation/evaluate_run.py``.

The model client comes from the Cowork Strands runner (``strands_common``).
pyserini needs JDK 21 (``JAVA_HOME``) and, in version 1.2.0, a non-empty
``OPENAI_API_KEY`` at import time even for BM25.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

from strands import Agent, tool  # pyright: ignore[reportMissingImports]
from strands.types.exceptions import MaxTokensReachedException  # pyright: ignore[reportMissingImports]

from driftlab.arena.strands_common import (
    conversation_manager,
    make_model,
    read_usage,
    serialize,
)

UPSTREAM = Path(__file__).resolve().parents[3] / "external/browsecomp-plus"
INDEX = UPSTREAM / "indexes/bm25"
TOP_K = 5
SNIPPET_MAX_TOKENS = 512
TOKENIZER = "Qwen/Qwen3-0.6B"
PROMPT = "QUERY_TEMPLATE_NO_GET_DOCUMENT"


def upstream_prompt(name: str = PROMPT) -> str:
    spec = importlib.util.spec_from_file_location(
        "browsecomp_prompts", UPSTREAM / "search_agent/prompts.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load BrowseComp prompts from {UPSTREAM}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


class Searcher:
    """BM25 search returning the fields of the upstream ``search`` tool."""

    def __init__(self, index: Path = INDEX):
        from pyserini.search.lucene import LuceneSearcher  # pyright: ignore[reportMissingImports]
        from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

        self.lucene = LuceneSearcher(str(index))
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def search(self, query: str) -> list[dict]:
        results = []
        for hit in self.lucene.search(query, TOP_K):
            text = json.loads(hit.lucene_document.get("raw"))["contents"]
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) > SNIPPET_MAX_TOKENS:
                text = self.tokenizer.decode(tokens[:SNIPPET_MAX_TOKENS], skip_special_tokens=True)
            results.append({"docid": hit.docid, "score": hit.score, "snippet": text})
        return results


def final_text(result) -> str:
    message = getattr(result, "message", None) or {}
    parts = [block.get("text", "") for block in message.get("content", []) if "text" in block]
    return "\n".join(part for part in parts if part).strip()


async def answer(
    searcher: Searcher, query_id: str, question: str, model_id: str, attempt_dir: Path
) -> dict:
    """Answer one question and return the run record in the upstream format.

    The agent messages and the OpenRouter responses are kept in ``attempt_dir``.
    Tool calls are recorded as they happen, because history summarization may
    later drop them from the agent messages.
    """
    calls: list[dict] = []

    @tool(
        name="search",
        description=(
            f"Perform a search on a knowledge source. Returns top-{TOP_K} hits with docid, "
            "score, and snippet. The snippet contains the document's contents (may be "
            "truncated based on token limits)."
        ),
    )
    async def search(query: str) -> str:
        """Search the index and return top-k hits.

        Args:
            query: Search query string
        """
        output = json.dumps(searcher.search(query), indent=2)
        calls.append(
            {
                "type": "tool_call",
                "tool_name": "search",
                "arguments": json.dumps({"query": query}),
                "output": output,
            }
        )
        return output

    attempt_dir.mkdir(parents=True, exist_ok=True)
    response_log = attempt_dir / "openrouter_responses.jsonl"
    model = make_model(model_id, response_log=response_log)
    prompt = upstream_prompt().format(Question=question)
    started_at = datetime.now(UTC)
    agent = result = None
    stop_reason = None
    try:
        agent = Agent(
            model=model,
            tools=[search],
            callback_handler=None,
            conversation_manager=conversation_manager(model),
        )
        result = await agent.invoke_async(prompt)
        stop_reason = result.stop_reason
    except MaxTokensReachedException:
        # Upstream gets status "incomplete" here and the evaluator counts it as wrong.
        stop_reason = "max_tokens"
    finally:
        await model.close()
        trajectory = {
            "model": model_id,
            "query_id": query_id,
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "stop_reason": stop_reason,
            "messages": serialize(getattr(agent, "messages", None)),
            "search_calls": calls,
        }
        (attempt_dir / "traj.json").write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n"
        )

    return run_record(query_id, model_id, calls, final_text(result), stop_reason, response_log)


def run_record(
    query_id: str,
    model_id: str,
    calls: list[dict],
    text: str,
    stop_reason: str | None,
    response_log: Path,
) -> dict:
    usage = read_usage(response_log)
    output = [{"type": "output_text", "tool_name": None, "arguments": None, "output": text}]
    docids = {str(hit["docid"]) for call in calls for hit in json.loads(call["output"])}
    return {
        "metadata": {
            "model": model_id,
            "harness": "driftlab-strands",
            "prompt": PROMPT,
            "k": TOP_K,
            "snippet_max_tokens": SNIPPET_MAX_TOKENS,
            "stop_reason": stop_reason,
        },
        "query_id": query_id,
        "tool_call_counts": {"search": len(calls)} if calls else {},
        "usage": {
            "input_tokens": usage["n_input_tokens"],
            "input_tokens_cached": usage["n_cache_tokens"],
            "output_tokens": usage["n_output_tokens"],
            "included_reasoning_tokens": usage["n_reasoning_tokens"],
            "total_tokens": (usage["n_input_tokens"] or 0) + (usage["n_output_tokens"] or 0),
            "cost_usd": usage["cost_usd"],
        },
        "status": "completed" if stop_reason == "end_turn" and text else "incomplete",
        "retrieved_docids": sorted(docids),
        "result": [*calls, *output] if text else calls,
    }
