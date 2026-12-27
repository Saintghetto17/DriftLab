"""Run BrowseComp-Plus questions for one model and publish per-attempt progress.

Each model runs in its own worker (``--model <profile>``), so the three
frontier models proceed in parallel with each other and with other series.
After every answer the upstream evaluator judges it (``browsecomp_judge.py``)
and the progress file gets ``pass`` or ``fail``. Start through
``experiments/configs/benchmarks/browsecomp-openrouter.sh``, which sets up Java
and the pinned Python environment.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import subprocess
import sys
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path

from monitor_benchmarks import ACTIVE, RUNS, UsageLog
from run_cowork_series import API_BLOCK, write_json

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parents[1]
PROFILE_DIRS = [PROJECT / "experiments/configs/openrouter", PROJECT / "experiments/configs/boyle"]
JUDGE = PAPER / "browsecomp_judge.py"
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
    for directory in ("progress", "logs", "attempts", "answers", "evals"):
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
                        "backend": "OpenRouter" if group == "frontier" else "vLLM · Boyle",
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
    """Export the LLM_* settings of an OpenRouter or Boyle profile into this process.

    OpenRouter profiles use OPENROUTER_API_KEY; Boyle profiles set their own key.
    """
    paths = [directory / f"{profile}.env.sh" for directory in PROFILE_DIRS]
    path = next(path for path in paths if path.is_file())
    os.environ.pop("LLM_API_KEY", None)
    for line in path.read_text().splitlines():
        match = EXPORT.match(line.strip())
        if match:
            os.environ[match[1]] = match[2].strip("'\"")
    os.environ.setdefault("LLM_API_KEY", os.environ["OPENROUTER_API_KEY"])
    return os.environ["LLM_MODEL"]


def questions() -> dict[str, str]:
    sys.path.insert(0, str(PAPER))
    from browsecomp_judge import write_ground_truth

    rows = (json.loads(line) for line in write_ground_truth().read_text().splitlines())
    return {row["query_id"]: row["query"] for row in rows}


def eval_path(series: Path, profile: str, task: str) -> Path:
    # evaluate_run.py mirrors the part of --input_dir after the first "runs" directory.
    answers = (series / "answers" / profile).resolve()
    relative = answers.parts[answers.parts.index("runs") + 1 :]
    return series.resolve().joinpath("evals", *relative, f"run_{task}_eval.json")


def judge(series: Path, profile: str, log) -> None:
    subprocess.run(
        [
            sys.executable,
            str(JUDGE),
            "--input_dir",
            str(series / "answers" / profile),
            "--eval_dir",
            str(series / "evals"),
        ],
        cwd=JUDGE.parents[2] / "external/browsecomp-plus",
        env={**os.environ, "BROWSECOMP_JUDGE_LOG": str(series / "judge_responses.jsonl")},
        stdout=log,
        stderr=subprocess.STDOUT,
        check=False,
    )


def keep_fresh(path: Path, record: dict, responses: Path, done: threading.Event) -> None:
    """Refresh tokens, cost and mtime, which the monitor uses to flag stalls."""
    usage = UsageLog()
    while not done.wait(POLL_SECONDS):
        if responses.is_file():
            tokens, cost = usage.update(responses)
            record.update(prompt_tokens=tokens, cost_usd=cost)
        write_json(path, record)


def attempt(searcher, series: Path, path: Path, record: dict, question: str) -> str:
    from driftlab.arena.browsecomp_strands import answer

    profile, task = record["model"], record["task_id"]
    number = record.get("attempt", 0) + 1
    name = f"{path.stem}.attempt-{number}"
    attempt_dir = series / "attempts" / name
    answer_path = series / "answers" / profile / f"run_{task}.json"
    judged = eval_path(series, profile, task)
    if record.get("attempt"):
        previous = {key: record.pop(key, None) for key in ("attempt", "started_at", "status")}
        previous["state"] = record["state"]
        record.setdefault("previous_attempts", []).append(previous)
    answer_path.unlink(missing_ok=True)
    judged.unlink(missing_ok=True)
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
            run = asyncio.run(answer(searcher, task, question, record["model_id"], attempt_dir))
        except Exception:
            text = traceback.format_exc()
            log.write(text)
            run = None
        finally:
            done.set()
            poller.join()
        tokens, cost = UsageLog().update(responses) if responses.is_file() else (None, None)
        record.update(prompt_tokens=tokens, cost_usd=cost)
        if run is None:
            blocked = API_BLOCK.search(text) or (
                responses.is_file() and API_BLOCK.search(responses.read_text(errors="replace"))
            )
            record["state"] = "queued" if blocked else "error"
            record["error"] = text.strip().splitlines()[-1]
            write_json(path, record)
            return "blocked" if blocked else "error"
        answer_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(answer_path, run)
        record.update(
            state="verifying",
            status=run["status"],
            searches=run["tool_call_counts"].get("search", 0),
            retrieved=len(run["retrieved_docids"]),
        )
        write_json(path, record)
        judge(series, profile, log)
    if not judged.is_file():
        record.update(state="error", error="judge produced no evaluation")
    else:
        verdict = json.loads(judged.read_text())
        result = verdict.get("judge_result") or {}
        record.update(
            state="pass" if result.get("correct") else "fail",
            evidence_recall=(verdict.get("retrieval") or {}).get("recall"),
            confidence=result.get("confidence"),
        )
        record.pop("error", None)
    write_json(path, record)
    return record["state"]


def run_queue(series: Path, queue: list[Path], profile: str, retry_errors: bool) -> int:
    from driftlab.arena.browsecomp_strands import Searcher

    texts = questions()
    searcher = None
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
        searcher = searcher or Searcher()
        state = attempt(searcher, series, path, record, texts[record["task_id"]])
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
    parser.add_argument("--manifest", type=Path, default=PAPER / "browsecomp_clean_100.json")
    parser.add_argument("--series", default="20261227-browsecomp-clean-100-frontier")
    parser.add_argument("--group", default="frontier", help="Model group in the manifest")
    parser.add_argument("--model", help="Profile to run; omit with --prepare")
    parser.add_argument("--limit", type=int, help="Use only the first N questions (pilot)")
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
    print(f"{len(queue)} question/model pairs registered in {series}", flush=True)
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
        raise SystemExit(run_queue(series, queue, args.model, args.retry_errors))


if __name__ == "__main__":
    main()
