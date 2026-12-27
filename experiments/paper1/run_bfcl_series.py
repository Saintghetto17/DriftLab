"""Run BFCL V4 multi-turn tasks for one model and publish per-attempt progress.

Each model runs in its own worker (``--model <profile>``), so the models proceed in
parallel with each other and with other series. Every task is answered by
``driftlab.arena.bfcl_strands`` and written as one entry of a BFCL result file; after
each task the official BFCL checker scores that entry and the progress file gets
``pass`` or ``fail``. Start through ``experiments/configs/benchmarks/bfcl-multi-turn.sh``,
which sets up the pinned Python environment and the BFCL import path.
"""

from __future__ import annotations

import argparse
import asyncio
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
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
EXPORT = re.compile(r"^export ([A-Z_][A-Z0-9_]*)=(.*)$")
POLL_SECONDS = 30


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
    for directory in ("progress", "logs", "attempts", "results", "scores"):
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
    """Load the Boyle agent profile."""
    path = PROFILE_DIR / f"{profile}.env.sh"
    os.environ.pop("LLM_API_KEY", None)
    for line in path.read_text().splitlines():
        match = EXPORT.match(line.strip())
        if match:
            os.environ[match[1]] = match[2].strip("'\"")
    os.environ.setdefault("LLM_API_KEY", "EMPTY")
    return os.environ["LLM_MODEL"]


def result_file(series: Path, profile: str, category: str) -> Path:
    return series / "results" / profile / f"BFCL_v4_{category}_result.json"


def append_result(path: Path, entry: dict) -> None:
    """Append one entry in BFCL's result format, replacing an earlier entry of the same id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if path.is_file():
        kept = [
            line
            for line in path.read_text().splitlines()
            if line.strip() and json.loads(line)["id"] != entry["id"]
        ]
    kept.append(json.dumps(entry, ensure_ascii=False))
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(kept) + "\n")
    temporary.replace(path)


def keep_fresh(path: Path, record: dict, responses: Path, done: threading.Event) -> None:
    """Refresh tokens, cost and mtime, which the monitor uses to flag stalls."""
    usage = UsageLog()
    while not done.wait(POLL_SECONDS):
        if responses.is_file():
            tokens, cost = usage.update(responses)
            record.update(prompt_tokens=tokens, cost_usd=cost)
        write_json(path, record)


def attempt(tasks: dict, series: Path, path: Path, record: dict, category: str) -> str:
    from driftlab.arena.bfcl_eval import score_results
    from driftlab.arena.bfcl_strands import run_task

    profile, task = record["model"], record["task_id"]
    number = record.get("attempt", 0) + 1
    name = f"{path.stem}.attempt-{number}"
    attempt_dir = series / "attempts" / name
    results = result_file(series, profile, category)
    if record.get("attempt"):
        previous = {key: record.pop(key, None) for key in ("attempt", "started_at", "status")}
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
    )
    write_json(path, record)
    print(f"START {profile} {task} {name}", flush=True)
    done = threading.Event()
    responses = attempt_dir / "openrouter_responses.jsonl"
    poller = threading.Thread(target=keep_fresh, args=(path, record, responses, done))
    poller.start()
    with log_path.open("x") as log:
        try:
            entry = asyncio.run(
                run_task(tasks[task], record["model_id"], attempt_dir, f"{name}_{task}")
            )
        except Exception:
            text = traceback.format_exc()
            log.write(text)
            entry = None
        finally:
            done.set()
            poller.join()
        tokens, cost = UsageLog().update(responses) if responses.is_file() else (None, None)
        record.update(prompt_tokens=tokens, cost_usd=cost)
        if entry is None:
            blocked = API_BLOCK.search(text) or (
                responses.is_file() and API_BLOCK.search(responses.read_text(errors="replace"))
            )
            record["state"] = "queued" if blocked else "error"
            record["error"] = text.strip().splitlines()[-1]
            write_json(path, record)
            return "blocked" if blocked else "error"
        append_result(results, entry)
        record.update(
            state="verifying",
            status="completed" if isinstance(entry["result"], list) else "error_during_inference",
            turns=len(entry["result"]) if isinstance(entry["result"], list) else 0,
            steps=sum(len(turn) for turn in entry["result"])
            if isinstance(entry["result"], list)
            else 0,
        )
        write_json(path, record)
        try:
            _, verdicts = score_results([entry], series / "scores" / name, profile, category)
            verdict = verdicts[task]
        except Exception:
            log.write(traceback.format_exc())
            verdict = None
    if verdict is None:
        record.update(state="error", error="BFCL checker produced no verdict")
    else:
        error = verdict["error"] or {}
        record.update(
            state="pass" if verdict["valid"] else "fail",
            checker_error=(error.get("error") or {}).get("error_type"),
        )
        record.pop("error", None)
        write_json(series / "attempts" / name / "verdict.json", verdict)
    write_json(path, record)
    return record["state"]


def run_queue(series: Path, queue: list[Path], profile: str, retry_errors: bool, category: str):
    from driftlab.arena.bfcl_strands import load_tasks

    tasks = {entry["id"]: entry for entry in load_tasks(category)}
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
        state = attempt(tasks, series, path, record, category)
        print(f"{state.upper()} {profile} {record['task_id']}", flush=True)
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
    parser.add_argument("--manifest", type=Path, default=PAPER / "bfcl_multi_turn_base_200.json")
    parser.add_argument("--series", default="20261227-bfcl-multi-turn-base-200")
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
    if args.limit:
        manifest = {**manifest, "tasks": manifest["tasks"][: args.limit]}
    series = RUNS / args.series
    series.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("BFCL_PROJECT_ROOT", str(series / "bfcl_project"))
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
        raise SystemExit(
            run_queue(series, queue, args.model, args.retry_errors, manifest["test_category"])
        )


if __name__ == "__main__":
    sys.exit(main())
