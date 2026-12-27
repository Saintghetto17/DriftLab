"""Strands agent for Harbor tasks, built on the Cowork Bench Strands runner.

Harbor loads it with ``-a driftlab.arena.harbor_strands:StrandsHarborAgent``.
The model wrapper, OpenRouter response log and history summarization come from
``external/cowork_bench/strands_runner``, so Terminal-Bench and Cowork runs share
the same model client. Model settings are read from the ``LLM_*`` variables of an
OpenRouter profile in ``experiments/configs/openrouter``.

Pinned versions match the Cowork image: harbor 0.25.0, strands-agents 1.42.0,
litellm 1.110.2, mcp 1.30.0, openai 3.57.0, httpx 0.28.1.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from harbor.agents.base import BaseAgent  # pyright: ignore[reportMissingImports]
from harbor.environments.base import BaseEnvironment  # pyright: ignore[reportMissingImports]
from harbor.models.agent.context import AgentContext  # pyright: ignore[reportMissingImports]
from strands import Agent, tool  # pyright: ignore[reportMissingImports]

from driftlab.arena.strands_common import (
    conversation_manager,
    cowork_model_module,
    read_usage,
    serialize,
)

OUTPUT_LIMIT = 30_000
COMMAND_TIMEOUT_SEC = 600

SYSTEM_PROMPT = """\
You are an autonomous agent that completes a task inside a Linux container.
Use the bash tool to inspect the environment, run commands and edit files.
Each bash call starts a new non-interactive shell: files persist between calls,
but the working directory and shell variables do not. Start services that must
keep running in the background with nohup and redirect their output to a file.
Work until the task is done, then stop calling tools and reply with a short summary."""


def truncate(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT:
        return text
    half = OUTPUT_LIMIT // 2
    return f"{text[:half]}\n[... {len(text) - OUTPUT_LIMIT} characters omitted ...]\n{text[-half:]}"


class StrandsHarborAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "driftlab-strands"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        @tool
        async def bash(command: str, timeout_sec: int = COMMAND_TIMEOUT_SEC) -> str:
            """Run a shell command in the task container.

            Args:
                command: Command for bash -c.
                timeout_sec: Time limit for this command in seconds.
            """
            try:
                result = await environment.exec(command, timeout_sec=timeout_sec)
            except Exception as error:
                return f"Command failed to run: {type(error).__name__}: {error}"
            parts = [f"exit_code: {result.return_code}"]
            if result.stdout:
                parts.append(f"stdout:\n{result.stdout}")
            if result.stderr:
                parts.append(f"stderr:\n{result.stderr}")
            return truncate("\n".join(parts))

        response_log = self.logs_dir / "openrouter_responses.jsonl"
        model = cowork_model_module().make_model(self.model_name, response_log=response_log)
        started_at = datetime.now(UTC)
        agent = result = None
        try:
            agent = Agent(
                model=model,
                system_prompt=SYSTEM_PROMPT,
                tools=[bash],
                callback_handler=None,
                conversation_manager=conversation_manager(model),
            )
            result = await agent.invoke_async(instruction)
        finally:
            await model.close()
            trajectory = {
                "model": self.model_name,
                "started_at": started_at.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "stop_reason": getattr(result, "stop_reason", None),
                "system_prompt": SYSTEM_PROMPT,
                "instruction": instruction,
                "messages": serialize(getattr(agent, "messages", None)),
            }
            (self.logs_dir / "traj.json").write_text(
                json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n"
            )
            usage = read_usage(response_log)
            for field in ("n_input_tokens", "n_output_tokens", "n_cache_tokens", "cost_usd"):
                setattr(context, field, usage[field])
            context.metadata = {"stop_reason": trajectory["stop_reason"]}
