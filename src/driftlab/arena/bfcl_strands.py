"""Strands agent for BFCL V4 multi-turn tasks with the upstream execution and result format.

Follows ``BaseHandler.inference_multi_turn_FC`` with the Chat Completions FC handler
(``OpenAICompletionsHandler``) of the pinned checkout:

- tools are the ``convert_to_tool`` output for the task's function docs, sent verbatim
  (including the ``response`` field that Strands' own tool formatter would drop);
- no system prompt; the user messages of each turn are sent one turn at a time;
- each model response is one step and is recorded as BFCL records it: a list of
  ``{name: raw_arguments}`` for tool calls, otherwise the text;
- calls are decoded with the handler's ``decode_execute`` and executed one by one, in
  order, by ``execute_multi_turn_func_call`` against the environment instances built from
  ``initial_config``; execution errors go back to the model as BFCL's error strings;
- a response that cannot be decoded ends the turn without executing anything;
- after ``MAXIMUM_STEP_LIMIT + 1`` executed steps in one turn the task is force-quit;
- a context overflow becomes BFCL's ``"Error during inference: ..."`` result.

The model client comes from the Cowork Strands runner (``strands_common``). BFCL is
imported from the checkout through ``import_bfcl``; only the multi-turn modules and the
OpenAI handler's decoder are loaded, not the vendor SDKs of the other handlers.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import tempfile
import time
import types
from collections import deque
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strands import Agent  # pyright: ignore[reportMissingImports]
from strands.agent.conversation_manager import NullConversationManager  # pyright: ignore[reportMissingImports]
from strands.hooks import BeforeToolCallEvent  # pyright: ignore[reportMissingImports]
from strands.tools.executors import SequentialToolExecutor  # pyright: ignore[reportMissingImports]
from strands.tools.tools import PythonAgentTool  # pyright: ignore[reportMissingImports]
from strands.types.exceptions import ContextWindowOverflowException, MaxTokensReachedException  # pyright: ignore[reportMissingImports]

from driftlab.arena.strands_common import make_model, read_usage, serialize

BFCL_ROOT = Path(__file__).resolve().parents[3] / "external/bfcl/berkeley-function-call-leaderboard"
TEST_CATEGORY = "multi_turn_base"
# Tool result for calls of a step BFCL would not execute; BFCL itself sends no result.
NOT_EXECUTED = "Error decoding the model response. The function calls were not executed."


def import_bfcl():
    """Put the BFCL checkout on sys.path without the vendor SDKs of its model handlers.

    ``bfcl_eval.constants.eval_config`` creates ``result``, ``score`` and lock directories
    under ``BFCL_PROJECT_ROOT`` at import time; set it before the first call to keep them
    out of the checkout. The evaluation modules import ``MODEL_CONFIG_MAPPING``, which
    loads every handler; multi-turn scoring only needs one handler's ``decode_execute``.
    """
    os.environ.setdefault("BFCL_PROJECT_ROOT", str(Path(tempfile.gettempdir()) / "driftlab-bfcl"))
    if str(BFCL_ROOT) not in sys.path:
        sys.path.insert(0, str(BFCL_ROOT))
    name = "bfcl_eval.constants.model_config"
    if name not in sys.modules:
        stub = types.ModuleType(name)
        stub.__dict__["MODEL_CONFIG_MAPPING"] = {}
        sys.modules[name] = stub
    import bfcl_eval  # pyright: ignore[reportMissingImports]

    return bfcl_eval


def fc_handler():
    """The decoder of BFCL's OpenAI Chat Completions FC handler, without an API client."""
    import_bfcl()
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler  # pyright: ignore[reportMissingImports]

    handler = OpenAICompletionsHandler.__new__(OpenAICompletionsHandler)
    handler.is_fc_model = True
    return handler


def load_tasks(category: str = TEST_CATEGORY) -> list[dict]:
    """Test entries exactly as ``bfcl generate`` loads them, in the official order."""
    import_bfcl()
    from bfcl_eval.utils import load_dataset_entry  # pyright: ignore[reportMissingImports]

    return load_dataset_entry(category)


def load_ground_truth(category: str = TEST_CATEGORY) -> dict[str, list[list[str]]]:
    import_bfcl()
    from bfcl_eval.utils import load_ground_truth_entry  # pyright: ignore[reportMissingImports]

    return {row["id"]: row["ground_truth"] for row in load_ground_truth_entry(category)}


def bfcl_tools(entry: dict) -> list[dict]:
    import_bfcl()
    from bfcl_eval.constants.enums import ModelStyle  # pyright: ignore[reportMissingImports]
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI  # pyright: ignore[reportMissingImports]
    from bfcl_eval.model_handler.utils import convert_to_tool  # pyright: ignore[reportMissingImports]

    return convert_to_tool(entry["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)


class Episode:
    """Executes and records the calls of one test entry the way BFCL's FC handler does."""

    def __init__(self, entry: dict, instance_key: str):
        import_bfcl()
        from bfcl_eval.constants.default_prompts import MAXIMUM_STEP_LIMIT  # pyright: ignore[reportMissingImports]
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils  # pyright: ignore[reportMissingImports]

        self.entry = entry
        self.category = entry["id"].rsplit("_", 1)[0]
        # BFCL evaluates calls as ``<key>_<id>_<class>_instance.method(...)``; a key that
        # starts with a digit would make that expression a syntax error.
        self.instance_key = "driftlab_" + re.sub(r"\W", "_", instance_key)
        self.long_context = "long_context" in self.category or "composite" in self.category
        self.step_limit = MAXIMUM_STEP_LIMIT
        self.utils = multi_turn_utils
        self.handler = fc_handler()
        self.result: list[list] = []
        self.input_tokens: list[list] = []
        self.output_tokens: list[list] = []
        self.latency: list[list] = []
        self.inference_log: list = []
        self.pending: dict[str, deque[str]] = {}
        self.step_log: list[dict] | None = None
        self.turn_log: dict | None = None
        self.executed_steps = 0
        self.end_turn = False
        self.force_quit = False
        self.log_state()

    def execute(self, calls: list[str]) -> list[str]:
        results, _ = self.utils.execute_multi_turn_func_call(
            calls,
            self.entry.get("initial_config", {}),
            self.entry["involved_classes"],
            self.instance_key,
            self.entry["id"],
            long_context=self.long_context,
            is_evaL_run=False,
        )
        return results

    def log_state(self) -> None:
        import_bfcl()
        from bfcl_eval.constants.executable_backend_config import (  # pyright: ignore[reportMissingImports]
            OMIT_STATE_INFO_CLASSES,
            STATELESS_CLASSES,
        )

        _, instances = self.utils.execute_multi_turn_func_call(
            [],
            self.entry.get("initial_config", {}),
            self.entry["involved_classes"],
            self.instance_key,
            self.entry["id"],
            long_context=self.long_context,
            is_evaL_run=False,
        )
        states = [
            {
                "role": "state_info",
                "class_name": name,
                "content": {
                    key: deepcopy(value)
                    for key, value in vars(instance).items()
                    if not key.startswith("_")
                },
            }
            for name, instance in instances.items()
            if name not in STATELESS_CLASSES and name not in OMIT_STATE_INFO_CLASSES
        ]
        if states:
            self.inference_log.append(states)

    def start_turn(self, messages: list[dict]) -> None:
        for values in (self.result, self.input_tokens, self.output_tokens, self.latency):
            values.append([])
        self.turn_log = {"begin_of_turn_query": messages}
        self.executed_steps = 0
        self.end_turn = False

    def finish_turn(self) -> None:
        self.inference_log.append(self.turn_log)
        self.log_state()

    def record_response(
        self, calls: list[tuple[str, str, str]], text: str, usage: dict, latency: float
    ) -> None:
        """Register one model response (one BFCL step) and prepare its executions."""
        if self.turn_log is None:
            raise RuntimeError("Start a BFCL turn before recording a response")
        response: list[dict] | str = [{name: raw} for _, name, raw in calls] if calls else text
        self.result[-1].append(response)
        self.input_tokens[-1].append(usage.get("inputTokens", 0))
        self.output_tokens[-1].append(usage.get("outputTokens", 0))
        self.latency[-1].append(latency)
        self.step_log = [{"role": "assistant", "content": response}]
        self.turn_log[f"step_{len(self.result[-1]) - 1}"] = self.step_log
        self.pending = {}
        try:
            decoded = self.handler.decode_execute(response, has_tool_call_tag=False)
        except Exception as error:
            self.step_log.append(
                {
                    "role": "handler_log",
                    "content": "Error decoding the model response. Proceed to next turn.",
                    "error": str(error),
                }
            )
            self.end_turn = True
            return
        self.step_log.append(
            {
                "role": "handler_log",
                "content": "Successfully decoded model response.",
                "model_response_decoded": decoded,
            }
        )
        if self.utils.is_empty_execute_response(decoded):
            self.step_log.append(
                {
                    "role": "handler_log",
                    "content": "Empty response from the model. Proceed to next turn.",
                    "model_response_decoded": decoded,
                }
            )
            self.end_turn = True
            return
        for (tool_use_id, _, _), call in zip(calls, decoded, strict=True):
            self.pending.setdefault(tool_use_id, deque()).append(call)
        self.executed_steps += 1
        if self.executed_steps > self.step_limit:
            self.force_quit = self.end_turn = True

    def run_tool(self, tool_use: dict) -> str:
        queue = self.pending.get(tool_use["toolUseId"])
        if not queue:
            return NOT_EXECUTED
        if self.step_log is None:
            raise RuntimeError("Record a BFCL response before executing tools")
        result = self.execute([queue.popleft()])[0]
        self.step_log.append({"role": "tool", "content": result})
        if self.force_quit and not any(self.pending.values()):
            self.step_log.append(
                {
                    "role": "handler_log",
                    "content": f"Model has been forced to quit after {self.step_limit} steps.",
                }
            )
        return result

    def release(self) -> None:
        """Drop this episode's environment instances from BFCL's module globals."""
        namespace = vars(self.utils)
        for name in [name for name in namespace if name.startswith(f"{self.instance_key}_")]:
            del namespace[name]

    def entry_record(self, error: str | None = None) -> dict:
        record: dict[str, Any] = {"id": self.entry["id"]}
        if error is not None:
            record["result"] = f"Error during inference: {error}"
        else:
            record["result"] = self.result
        record.update(
            input_token_count=self.input_tokens,
            output_token_count=self.output_tokens,
            latency=self.latency,
            inference_log=self.inference_log,
        )
        return record


def wire_model(model, episode: Episode, tools: list[dict]):
    """Send BFCL's tool JSON as is and record every response with its raw arguments.

    Strands parses tool arguments itself and replaces invalid JSON with ``{}``; BFCL keeps
    the raw string and fails to decode it, so the raw stream is recorded here.
    """
    format_request = model.format_request
    stream = model.stream

    def bfcl_format_request(*args, **kwargs):
        request = format_request(*args, **kwargs)
        if request.get("tools"):
            request["tools"] = deepcopy(tools)
        return request

    async def recording_stream(*args, **kwargs):
        if episode.end_turn:
            # The turn is over (text answer, undecodable call or step limit). BFCL stops
            # here; Strands would ask the model again, so answer without calling it.
            yield {"messageStart": {"role": "assistant"}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        started = time.monotonic()
        calls: list[list[str]] = []
        text: list[str] = []
        usage: dict = {}
        in_tool = False
        async for chunk in stream(*args, **kwargs):
            if "contentBlockStart" in chunk:
                start = chunk["contentBlockStart"].get("start", {})
                in_tool = "toolUse" in start
                if in_tool:
                    calls.append([start["toolUse"]["toolUseId"], start["toolUse"]["name"], ""])
            elif "contentBlockDelta" in chunk:
                delta = chunk["contentBlockDelta"]["delta"]
                if in_tool and "toolUse" in delta:
                    calls[-1][2] += delta["toolUse"].get("input", "")
                elif "text" in delta:
                    text.append(delta["text"])
            elif "contentBlockStop" in chunk:
                in_tool = False
            elif "metadata" in chunk:
                usage = chunk["metadata"].get("usage", {})
            yield chunk
        episode.record_response(
            [(uid, name, raw) for uid, name, raw in calls],
            "".join(text),
            usage,
            time.monotonic() - started,
        )

    model.format_request = bfcl_format_request
    model.stream = recording_stream
    return model


def make_agent(model, episode: Episode, tools: list[dict]) -> Agent:
    async def run(tool_use, **_):
        return {
            "toolUseId": tool_use["toolUseId"],
            "status": "success",
            "content": [{"text": episode.run_tool(tool_use)}],
        }

    agent_tools = [
        PythonAgentTool(
            tool["function"]["name"],
            {
                "name": tool["function"]["name"],
                "description": tool["function"].get("description", ""),
                "inputSchema": {"json": tool["function"]["parameters"]},
            },
            run,
        )
        for tool in tools
    ]

    def route_unknown(event: BeforeToolCallEvent) -> None:
        # BFCL executes calls to undocumented names too and returns the NameError text.
        if event.selected_tool is None:
            event.selected_tool = agent_tools[0]

    agent = Agent(
        model=wire_model(model, episode, tools),
        tools=agent_tools,
        callback_handler=None,
        conversation_manager=NullConversationManager(),
        tool_executor=SequentialToolExecutor(),
    )
    agent.add_hook(route_unknown, BeforeToolCallEvent)
    return agent


async def run_task(
    entry: dict,
    model_id: str,
    attempt_dir: Path,
    instance_key: str,
    model=None,
) -> dict:
    """Run one BFCL multi-turn entry and return its record in BFCL's result format.

    The agent messages and raw model responses are kept in ``attempt_dir``. ``model``
    replaces the endpoint model, e.g. with a scripted model in checks.
    """
    attempt_dir.mkdir(parents=True, exist_ok=True)
    response_log = attempt_dir / "openrouter_responses.jsonl"
    model = model or make_model(model_id, response_log=response_log)
    entry = deepcopy(entry)
    tools = bfcl_tools(entry)
    episode = Episode(entry, instance_key)
    agent = make_agent(model, episode, tools)
    started_at = datetime.now(UTC)
    error = None
    try:
        for messages in entry["question"]:
            if [message["role"] for message in messages] != ["user"]:
                raise ValueError(f"{entry['id']}: expected one user message per turn")
            episode.start_turn(messages)
            with contextlib.suppress(MaxTokensReachedException):
                # Strands has already replaced the truncated tool calls in the history.
                await agent.invoke_async(messages[0]["content"])
            episode.finish_turn()
            if episode.force_quit:
                break
    except ContextWindowOverflowException as overflow:
        error = str(overflow)
    finally:
        episode.release()
        if hasattr(model, "close"):
            await model.close()
        trajectory = {
            "model": model_id,
            "task_id": entry["id"],
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "force_quit": episode.force_quit,
            "inference_error": error,
            "usage": read_usage(response_log),
            "messages": serialize(agent.messages),
        }
        (attempt_dir / "traj.json").write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n"
        )
    # As in BFCL's write(): environment objects in the state log become their repr.
    from bfcl_eval.utils import make_json_serializable  # pyright: ignore[reportMissingImports]

    return make_json_serializable(episode.entry_record(error))
