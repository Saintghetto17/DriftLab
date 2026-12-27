"""Run tau2-bench Retail tasks for one model and publish per-attempt progress.

Each model runs in its own worker (``--model <profile>``). A task is one
official text-v1 call: the released ``en``/``retail`` cell resolved by
``tau2.runner.presets`` with the frozen ``retail_50`` task, the official user
simulator, environment, orchestrator and reward computation. The agent under
test is ``driftlab.arena.tau2_strands``, which calls the model through the
shared Strands client. The user simulator and both judges run through tau2's
own litellm path, routed to OpenRouter. Pass means the official reward is 1.0.

Start through ``experiments/configs/benchmarks/tau2-retail.sh``, which pins
tau2 and its dependencies from the local checkout.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path

from monitor_benchmarks import ACTIVE, RUNS, UsageLog
from run_cowork_series import API_BLOCK, write_json

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parents[1]
PROFILE_DIR = PROJECT / "experiments/configs/boyle"
TAU2_SRC = PROJECT / "external/tau-bench/src"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
EXPORT = re.compile(r"^export ([A-Z_][A-Z0-9_]*)=(.*)$")
POLL_SECONDS = 30

# Official released-benchmark models (docs/running-the-benchmark.md, "Defaults"),
# routed to OpenRouter because the project has no OpenAI key. OpenRouter serves
# openai/gpt-5.5 as openai/gpt-5.5-20260423 and openai/gpt-5.4-mini as the
# official snapshot openai/gpt-5.4-mini-20260317 (canonical slugs checked on
# 2026-12-27 via https://openrouter.ai/api/v1/models).
USER_MODEL = "openrouter/openai/gpt-5.5"
USER_ARGS = {"reasoning_effort": "low"}
COMMUNICATE_JUDGE = "openrouter/openai/gpt-5.5"
COMMUNICATE_ARGS = {"reasoning_effort": "low"}
NL_JUDGE = "openrouter/openai/gpt-5.4-mini"
NL_ARGS = {"reasoning_effort": "low"}
SEED = 300
# Official tau2 only warns when a reply hits the token limit. Here a reply cut at
# LLM_MAX_TOKENS makes the simulation an infrastructure error, retried by --retry-errors.


def prepare(manifest: dict, series: Path, group: str) -> list[Path]:
    task_ids = [entry["task_id"] for entry in manifest["tasks"]]
    models = manifest["models"][group]
    identifiers = [*task_ids, *(model["profile"] for model in models)]
    if not task_ids or not models or any(not NAME.fullmatch(value) for value in identifiers):
        raise ValueError("Invalid tasks or profiles in manifest")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task IDs")
    frozen = series / "manifest.json"
    if frozen.is_file() and json.loads(frozen.read_text()) != manifest:
        raise ValueError("This series already has a different manifest")
    write_json(frozen, manifest)
    for directory in ("progress", "logs", "attempts", "tau2"):
        (series / directory).mkdir(exist_ok=True)
    strata = {entry["task_id"]: entry["stratum"] for entry in manifest["tasks"]}
    queue = []
    for index, task in enumerate(task_ids, 1):
        for model in models:
            path = series / "progress" / f"{index:03d}-{model['profile']}.json"
            if not path.exists():
                write_json(
                    path,
                    {
                        "benchmark": manifest["benchmark"],
                        "backend": "vLLM · Boyle",
                        "model": model["profile"],
                        "model_id": model["id"],
                        "task_id": task,
                        "stratum": strata[task],
                        "state": "queued",
                    },
                )
            queue.append(path)
    return queue


def load_profile(profile: str) -> str:
    """Load the Boyle agent profile independently of the simulator's API key."""
    path = PROFILE_DIR / f"{profile}.env.sh"
    os.environ.pop("LLM_API_KEY", None)
    for line in path.read_text().splitlines():
        match = EXPORT.match(line.strip())
        if match:
            os.environ[match[1]] = match[2].strip("'\"")
    os.environ.setdefault("LLM_API_KEY", "EMPTY")
    return os.environ["LLM_MODEL"]


def configure_tau2():
    """Point tau2's user simulator and judges at OpenRouter and register our agent."""
    sys.path.insert(0, str(TAU2_SRC))
    import litellm
    import tau2.config as config
    import tau2.evaluator.evaluator_nl_assertions as nl_assertions

    # OpenRouter reports the request cost in usage.cost; tau2 reads it through
    # litellm's completion_cost, which returns that value for OpenRouter calls.
    litellm.drop_params = True
    # The NL-assertion judge reads its model from module constants only.
    for module in (config, nl_assertions):
        module.DEFAULT_LLM_NL_ASSERTIONS = NL_JUDGE
        module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(NL_ARGS)
    from driftlab.arena import tau2_strands

    tau2_strands.register()
    return tau2_strands


CALL_LOG: dict = {"path": None, "lock": threading.Lock()}


def log_litellm_calls(path: Path) -> None:
    """Send user-simulator and judge call records of the current attempt to ``path``.

    The callback is registered once: litellm keeps the callback instance it saw
    first, so a new instance per attempt would keep writing to the first attempt.
    """
    import litellm
    from litellm.integrations.custom_logger import CustomLogger

    CALL_LOG["path"] = path
    if litellm.callbacks:
        return

    class CallLog(CustomLogger):
        def _write(self, kwargs, response, error=None):
            model = str(kwargs.get("model") or "")
            # The agent client also goes through litellm; its calls are in the raw log.
            if not model.removeprefix("openrouter/").startswith("openai/gpt-5"):
                return
            usage = getattr(response, "usage", None)
            record = {
                "time": datetime.now(UTC).isoformat(),
                "model": model,
                "response_model": getattr(response, "model", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "cost_usd": (kwargs.get("response_cost") if response is not None else None),
                "error": error,
            }
            with CALL_LOG["lock"], CALL_LOG["path"].open("a") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")

        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            self._write(kwargs, response_obj)

        def log_failure_event(self, kwargs, response_obj, start_time, end_time):
            self._write(kwargs, None, error=str(kwargs.get("exception"))[:2000])

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            self._write(kwargs, response_obj)

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            self._write(kwargs, None, error=str(kwargs.get("exception"))[:2000])

    litellm.callbacks = [CallLog()]


def judge_totals(path: Path) -> tuple[int | None, float | None]:
    if not path.is_file():
        return None, None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    tokens = [row["prompt_tokens"] for row in rows if row.get("prompt_tokens") is not None]
    costs = [row["cost_usd"] for row in rows if row.get("cost_usd") is not None]
    return (sum(tokens) if tokens else None, float(sum(costs)) if costs else None)


def totals(agent_log: Path, judge_log: Path):
    """Agent tokens and cost from the raw response log plus user and judge calls."""
    agent_tokens, agent_cost = UsageLog().update(agent_log) if agent_log.is_file() else (None, None)
    judge_tokens, judge_cost = judge_totals(judge_log)
    tokens = [value for value in (agent_tokens, judge_tokens) if value is not None]
    costs = [float(value) for value in (agent_cost, judge_cost) if value is not None]
    return (
        sum(tokens) if tokens else None,
        sum(costs) if costs else None,
        agent_tokens,
        float(agent_cost) if agent_cost is not None else None,
    )


def keep_fresh(path: Path, record: dict, logs: tuple[Path, Path], done: threading.Event) -> None:
    """Refresh tokens, cost and mtime, which the monitor uses to flag stalls."""
    while not done.wait(POLL_SECONDS):
        tokens, cost, _, _ = totals(*logs)
        record.update(prompt_tokens=tokens, cost_usd=cost)
        write_json(path, record)


def run_task(tau2_strands, task: str, model_id: str, output: Path, log) -> dict:
    """Run one official text-v1 retail call and return the simulation summary."""
    from tau2.data_model.semantic_communication import (
        CommunicateScoring,
        SemanticCommunicateSettings,
    )
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner import run_domain
    from tau2.runner.presets import BenchmarkRequest, resolve_benchmark

    template = TextRunConfig(
        agent=tau2_strands.AGENT_NAME,
        llm_agent=model_id,
        llm_args_agent={
            "client": "strands_common.make_model",
            "param_profile": os.environ.get("LLM_PARAM_PROFILE"),
            "temperature": float(os.environ.get("LLM_TEMPERATURE", "1.0")),
            "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "8192")),
            "top_p": os.environ.get("LLM_TOP_P") or None,
            "reasoning_effort": os.environ.get("LLM_REASONING_EFFORT") or None,
            "context_window": int(os.environ.get("LLM_CONTEXT_WINDOW", "32768")),
        },
        llm_user=USER_MODEL,
        llm_args_user=dict(USER_ARGS),
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(model=COMMUNICATE_JUDGE, model_args=COMMUNICATE_ARGS)
        ),
        task_ids=[task],
        num_trials=1,
        seed=SEED,
        max_concurrency=1,
        workers=0,
        log_level="INFO",
    )
    plan = resolve_benchmark(
        BenchmarkRequest(
            preset="text",
            template=template,
            output=output,
            languages=["en"],
            domains=["retail"],
        )
    )
    config = plan.configs[0]
    if config.task_ids != [task] or config.seed != SEED:
        raise ValueError(
            f"Resolved call differs from the request: {config.task_ids}, {config.seed}"
        )
    stdout = sys.stdout
    sys.stdout = log
    try:
        results = run_domain(config)
    finally:
        sys.stdout = stdout
    if len(results.simulations) != 1:
        raise RuntimeError(f"Expected one simulation, got {len(results.simulations)}")
    simulation = results.simulations[0]
    reward = simulation.reward_info.reward if simulation.reward_info else None
    return {
        "task_id": task,
        "local_task_id": simulation.task_id,
        "reward": reward,
        "termination_reason": str(
            getattr(simulation.termination_reason, "value", simulation.termination_reason)
        ),
        "reward_breakdown": (
            {
                str(getattr(k, "value", k)): v
                for k, v in (simulation.reward_info.reward_breakdown or {}).items()
            }
            if simulation.reward_info
            else None
        ),
        "error": (simulation.info or {}).get("error"),
        "n_messages": len(simulation.messages),
        "duration": simulation.duration,
        "results": str((output / "en-retail" / "results.json").relative_to(output.parent.parent)),
        "user_model": config.llm_user,
        "communicate_judge": config.communicate_scoring.judge.model,
        "nl_judge": NL_JUDGE,
    }


def attempt(tau2_strands, series: Path, path: Path, record: dict) -> str:
    profile, task = record["model"], record["task_id"]
    number = record.get("attempt", 0) + 1
    name = f"{path.stem}.attempt-{number}"
    attempt_dir = series / "attempts" / name
    output = series / "tau2" / name
    attempt_dir.mkdir(parents=True)
    if record.get("attempt"):
        previous = {key: record.pop(key, None) for key in ("attempt", "started_at", "reward")}
        previous["state"] = record["state"]
        record.setdefault("previous_attempts", []).append(previous)
    log_path = series / "logs" / f"{name}.log"
    record.update(
        state="running",
        attempt=number,
        attempt_dir=str(attempt_dir.relative_to(series)),
        attempt_log=str(log_path.relative_to(series)),
        started_at=datetime.now(UTC).isoformat(),
        prompt_tokens=None,
        cost_usd=None,
        reward=None,
    )
    write_json(path, record)
    print(f"START {profile} {task} {name}", flush=True)
    agent_log = attempt_dir / "openrouter_responses.jsonl"
    judge_log = attempt_dir / "tau2_calls.jsonl"
    os.environ[tau2_strands.RESPONSE_LOG] = str(agent_log)
    log_litellm_calls(judge_log)
    done = threading.Event()
    poller = threading.Thread(target=keep_fresh, args=(path, record, (agent_log, judge_log), done))
    poller.start()
    summary = None
    text = ""
    with log_path.open("x") as log:
        try:
            summary = run_task(tau2_strands, task, record["model_id"], output, log)
        except Exception:
            text = traceback.format_exc()
            log.write(text)
        finally:
            done.set()
            poller.join()
    tokens, cost, agent_tokens, agent_cost = totals(agent_log, judge_log)
    record.update(
        prompt_tokens=tokens,
        cost_usd=cost,
        agent_prompt_tokens=agent_tokens,
        agent_cost_usd=agent_cost,
    )
    failure = text or (summary or {}).get("error") or ""
    if summary is None or summary["termination_reason"] == "infrastructure_error":
        blocked = bool(API_BLOCK.search(failure)) or any(
            log.is_file() and API_BLOCK.search(log.read_text(errors="replace"))
            for log in (agent_log, judge_log)
        )
        record["state"] = "queued" if blocked else "error"
        record["error"] = (failure.strip().splitlines() or ["tau2 run failed"])[-1][:500]
        write_json(path, record)
        return "blocked" if blocked else "error"
    write_json(attempt_dir / "summary.json", summary)
    record.update(
        state="verifying",
        termination_reason=summary["termination_reason"],
        reward_breakdown=summary["reward_breakdown"],
    )
    write_json(path, record)
    reward = summary["reward"]
    if reward is None:
        record.update(state="error", error="tau2 produced no reward")
    else:
        record.update(state="pass" if reward == 1.0 else "fail", reward=reward)
        record.pop("error", None)
    write_json(path, record)
    return record["state"]


def run_queue(
    tau2_strands, series: Path, queue: list[Path], profile: str, retry_errors: bool
) -> int:
    consecutive_errors = 0
    for path in queue:
        record = json.loads(path.read_text())
        if record["model"] != profile:
            continue
        if record["state"] in ACTIVE:
            # The previous worker stopped mid-attempt; that attempt goes to previous_attempts.
            record["state"] = "interrupted"
        runnable = {"queued", "interrupted", *(["error"] if retry_errors else [])}
        if record["state"] not in runnable:
            continue
        state = attempt(tau2_strands, series, path, record)
        print(
            f"{state.upper()} {profile} {record['task_id']} reward={record.get('reward')}",
            flush=True,
        )
        if state == "blocked":
            print("Paused: OpenRouter rejected access or payment. Resume with the same series.")
            return 2
        consecutive_errors = consecutive_errors + 1 if state == "error" else 0
        if consecutive_errors == 3:
            print("Paused after three consecutive attempts without a verdict. Check logs.")
            return 3
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PAPER / "tau2_retail_50.json")
    parser.add_argument("--series", default="20261227-tau2-retail-50")
    parser.add_argument("--group", default="small", choices=["small"])
    parser.add_argument("--model", help="Profile to run; omit with --prepare")
    parser.add_argument("--limit", type=int, help="Use only the first N tasks (pilot)")
    parser.add_argument(
        "--context-window", type=int, help="Override LLM_CONTEXT_WINDOW of the profile"
    )
    parser.add_argument("--prepare", action="store_true", help="Register the queue without running")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if not NAME.fullmatch(args.series):
        parser.error(f"invalid series name: {args.series}")
    manifest = json.loads(args.manifest.read_text())
    profiles = [model["profile"] for model in manifest["models"][args.group]]
    if not args.prepare and args.model not in profiles:
        parser.error(f"--model must be one of {profiles}")
    if not args.prepare and not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("set OPENROUTER_API_KEY before launching")
    if args.limit:
        manifest = {**manifest, "tasks": manifest["tasks"][: args.limit]}
    series = RUNS / args.series
    series.mkdir(parents=True, exist_ok=True)
    queue = prepare(manifest, series, args.group)
    print(f"{len(queue)} task/model pairs registered in {series}", flush=True)
    if args.prepare:
        return
    with (series / f".runner-{args.model}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"{args.model} already has a running worker in this series")
        load_profile(args.model)
        if args.context_window:
            os.environ["LLM_CONTEXT_WINDOW"] = str(args.context_window)
        raise SystemExit(run_queue(configure_tau2(), series, queue, args.model, args.retry_errors))


if __name__ == "__main__":
    main()
