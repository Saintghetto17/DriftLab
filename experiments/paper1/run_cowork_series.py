"""Run a fixed Cowork task list serially and publish per-attempt progress."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from monitor_benchmarks import ACTIVE, OUTPUT, RUNS, Monitor

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parents[1]
LAUNCHER = PROJECT / "experiments/configs/benchmarks/cowork-openrouter.sh"
POOL = PROJECT / "external/cowork_bench/tasks/finalpool"
API_BLOCK = re.compile(
    r"insufficient credits|payment required|(?:HTTP|Error code:)\s*(?:401|402)",
    re.IGNORECASE,
)
GRADER_ACCESS = re.compile(
    r"github|cowork[-_]?bench|groundtruth|evaluation/main|evaluator\.py|grader", re.IGNORECASE
)


def grader_access(dump: Path) -> list[dict]:
    """Tool calls whose arguments look for the evaluator or answer keys."""
    calls = []
    for log in sorted(dump.glob("strands_*/*/openrouter_responses.jsonl")):
        names, arguments = {}, defaultdict(str)
        for line in log.open(errors="replace"):
            if '"event": "json"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            for choice in (record.get("payload") or {}).get("choices") or []:
                for call in (choice.get("delta") or {}).get("tool_calls") or []:
                    key = record["response_id"], call.get("index", 0)
                    function = call.get("function") or {}
                    names[key] = function.get("name") or names.get(key)
                    arguments[key] += function.get("arguments") or ""
        calls += [
            {"tool": names.get(key), "arguments": value[:300]}
            for key, value in arguments.items()
            if GRADER_ACCESS.search(value)
        ]
    return calls


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


def prepare(manifest: dict, series: Path) -> list[Path]:
    task_ids = [entry["task_id"] for entry in manifest["tasks"]]
    models = manifest["models"]
    identifiers = [*task_ids, *(model["profile"] for model in models)]
    if (
        not task_ids
        or not models
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) for value in identifiers)
    ):
        raise ValueError("Invalid tasks or profiles in manifest")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task IDs")
    if len({model["profile"] for model in models}) != len(models):
        raise ValueError("Duplicate model profiles")
    for task in task_ids:
        task_root = POOL / task
        if not (task_root / "groundtruth_workspace").is_dir():
            raise ValueError(f"{task}: missing groundtruth_workspace")
        if not (task_root / "evaluation/main.py").is_file():
            raise ValueError(f"{task}: missing evaluator")
    frozen = series / "manifest.json"
    if frozen.is_file() and json.loads(frozen.read_text()) != manifest:
        raise ValueError("This series already has a different manifest")
    write_json(frozen, manifest)
    progress_dir = series / "progress"
    progress_dir.mkdir(exist_ok=True)
    (series / "logs").mkdir(exist_ok=True)
    queue = []
    for index, task in enumerate(task_ids, 1):
        for model in models:
            profile = model["profile"]
            path = progress_dir / f"{index:03d}-{profile}.json"
            if not path.exists():
                write_json(
                    path,
                    {
                        "benchmark": manifest["benchmark"],
                        "backend": "OpenRouter",
                        "model": profile,
                        "model_id": model["id"],
                        "task_id": task,
                        "state": "queued",
                    },
                )
            queue.append(path)
    return queue


def inspect_attempt(monitor: Monitor, log: Path):
    content = log.read_text(errors="replace")
    matches = list(OUTPUT.finditer(content))
    task = dump = None
    if matches:
        last = matches[-1]
        dump = Path(last[1].strip())
        task = monitor.read_cowork_task(dump, log, content[last.end() :], "finished")
    return task, dump, bool(API_BLOCK.search(content))


def finish(path: Path, record: dict, monitor: Monitor, log: Path) -> str:
    task, dump, blocked = inspect_attempt(monitor, log)
    if dump:
        record["dump"] = str(dump)
        record["grader_access"] = grader_access(dump)
    if task:
        metrics = asdict(task)
        metrics.pop("name")
        record.update(metrics)
        if task.started_at:
            record["started_at"] = task.started_at.isoformat()
    else:
        record["state"] = "error"
    if blocked:
        # Keep the attempt log and allow the same task to run after billing/access is fixed.
        record["state"] = "queued"
        record.pop("started_at", None)
        record["prompt_tokens"] = record["cost_usd"] = None
    write_json(path, record)
    return "blocked" if blocked else record["state"]


def run_queue(series: Path, queue: list[Path], lock, retry_errors: bool) -> int:
    monitor = Monitor(RUNS)
    consecutive_errors = 0
    for path in queue:
        record = json.loads(path.read_text())
        if record["state"] in ACTIVE:
            prior_log = series / record["attempt_log"]
            if prior_log.is_file() and finish(path, record, monitor, prior_log) in {"pass", "fail"}:
                continue
            record = json.loads(path.read_text())
            record["state"] = "queued"
        if record["state"] != "queued" and not (retry_errors and record["state"] == "error"):
            continue
        attempt = record.get("attempt", 0) + 1
        if record["state"] == "error":
            fields = (
                "attempt",
                "attempt_log",
                "started_at",
                "exit_code",
                "prompt_tokens",
                "cost_usd",
                "dump",
                "grader_access",
            )
            previous = {field: record.pop(field) for field in fields if field in record}
            record.setdefault("previous_attempts", []).append({"state": "error", **previous})
        log = series / "logs" / f"{path.stem}.attempt-{attempt}.log"
        record.update(
            state="running",
            attempt=attempt,
            attempt_log=str(log.relative_to(series)),
            started_at=None,
            prompt_tokens=None,
            cost_usd=None,
        )
        with log.open("xb") as stream:
            write_json(path, record)
            print(f"START {record['model']} {record['task_id']} {log.name}", flush=True)
            result = subprocess.run(
                ["bash", str(LAUNCHER), record["model"], record["task_id"]],
                cwd=PROJECT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
                check=False,
            )
        record["exit_code"] = result.returncode
        state = finish(path, record, monitor, log)
        print(f"{state.upper()} {record['model']} {record['task_id']}", flush=True)
        if state == "blocked":
            print(
                "Series paused: OpenRouter rejected access or payment. Resume with the same series."
            )
            return 2
        consecutive_errors = consecutive_errors + 1 if state == "error" else 0
        if consecutive_errors == 3:
            print("Series paused after three consecutive attempts without a verdict. Check logs.")
            return 3
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PAPER / "cowork_clean_100.json")
    parser.add_argument("--series", default="20261227-cowork-clean-100")
    parser.add_argument("--prepare", action="store_true", help="Register the queue without running")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.series):
        parser.error("invalid series name")
    if not args.prepare and not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("set OPENROUTER_API_KEY before launching")
    series = RUNS / args.series
    series.mkdir(parents=True, exist_ok=True)
    with (series / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this series already has a running worker")
        queue = prepare(json.loads(args.manifest.read_text()), series)
        print(f"{len(queue)} task/model pairs registered in {series}", flush=True)
        if not args.prepare:
            raise SystemExit(run_queue(series, queue, lock, args.retry_errors))


if __name__ == "__main__":
    main()
